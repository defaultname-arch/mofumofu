#ifndef _WIN32

#include "platform.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace dsv41 {

#ifdef __linux__
namespace {

bool read_vram_counter(int fd, size_t& out) {
    if (fd < 0) return false;
    char line[32];
    const auto len = ::pread(fd, line, sizeof(line), 0);
    if (len <= 0) return false;
    const auto [end, error] = std::from_chars(line, line + len, out);
    return error == std::errc{} && (end == line + len || *end == '\n');
}

} // namespace

LinuxVramBudget::~LinuxVramBudget() {
    if (used_fd_ >= 0) ::close(used_fd_);
}

void LinuxVramBudget::init(const std::string& pci_address) {
    if (pci_address.empty()) return;
    std::string lower = pci_address;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string base = "/sys/bus/pci/devices/" + lower + "/mem_info_vram_";
    const int total_fd = ::open((base + "total").c_str(), O_RDONLY | O_CLOEXEC);
    if (total_fd < 0) return;
    const bool valid = read_vram_counter(total_fd, total_);
    ::close(total_fd);
    if (valid) used_fd_ = ::open((base + "used").c_str(), O_RDONLY | O_CLOEXEC);
    overhead_sampled_ = false;
    graphics_overhead_ = 0;
}

size_t LinuxVramBudget::available(size_t hip_free) const {
    if (!overhead_sampled_) {
        overhead_sampled_ = true;
        size_t used = 0;
        if (read_vram_counter(used_fd_, used) && total_ > 0) {
            const size_t sysfs_free = total_ > used ? total_ - used : 0;
            // Sample external graphics usage once: Linux sysfs mem_info_vram_used retains
            // freed process buffers until exit, so subtracting a one-time delta avoids false OOM.
            graphics_overhead_ = hip_free > sysfs_free ? hip_free - sysfs_free : 0;
        }
    }
    return hip_free > graphics_overhead_ ? hip_free - graphics_overhead_ : 0;
}
#endif

FileHandle::~FileHandle() {
    close();
}

FileHandle::FileHandle(FileHandle&& other) noexcept
    : fd_(other.fd_), mapped_(other.mapped_), size_(other.size_), path_(std::move(other.path_)) {
    other.fd_ = -1;
    other.mapped_ = nullptr;
    other.size_ = 0;
}

FileHandle& FileHandle::operator=(FileHandle&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        size_ = other.size_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

bool FileHandle::open_readonly(const std::string& path, std::string* err) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = "open failed for '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        if (err) *err = "fstat failed for '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    fd_ = fd;
    size_ = static_cast<uint64_t>(st.st_size);
    path_ = path;
    return true;
}

void FileHandle::close() {
    if (mapped_) {
        ::munmap(mapped_, static_cast<size_t>(size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    size_ = 0;
    path_.clear();
}

const uint8_t* FileHandle::map_readonly(std::string* err) {
    if (mapped_) return mapped_;
    if (fd_ < 0 || size_ == 0) {
        if (err) *err = "map_readonly on closed or empty file";
        return nullptr;
    }
    void* p = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        if (err) *err = "mmap failed for '" + path_ + "': " + std::strerror(errno);
        return nullptr;
    }
    mapped_ = static_cast<uint8_t*>(p);
    return mapped_;
}

bool FileHandle::warm_range(uint64_t offset, size_t nbytes, void* scratch, size_t scratch_bytes) const {
    if (fd_ < 0 || nbytes == 0 || !scratch || !scratch_bytes) return false;
    if (mapped_) {
        const uint64_t start = offset & ~static_cast<uint64_t>(4095);
        const size_t len = static_cast<size_t>(offset + nbytes - start);
        std::vector<unsigned char> vec((len + 4095) / 4096);
        if (::mincore(mapped_ + start, len, vec.data()) == 0) {
            bool all = true;
            for (unsigned char v : vec) {
                if (!(v & 1)) { all = false; break; }
            }
            if (all) return true;
        }
    }
    for (size_t done = 0; done < nbytes; done += scratch_bytes) {
        if (!pread_all(offset + done, scratch, std::min(scratch_bytes, nbytes - done), nullptr)) return false;
    }
    return true;
}

bool FileHandle::is_open() const {
    return fd_ >= 0;
}

bool FileHandle::pread_all(uint64_t offset, void* dst, size_t nbytes, std::string* err) const {
    if (fd_ < 0) {
        if (err) *err = "pread on closed FileHandle";
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd_, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = "pread failed on '" + path_ + "': " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "unexpected EOF on '" + path_ + "' at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

void* aligned_alloc_bytes(size_t alignment, size_t size, bool hugepage_hint) {
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    if (hugepage_hint && alignment < (2u << 20)) alignment = (2u << 20);
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, size == 0 ? alignment : size) != 0) {
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (hugepage_hint && size >= (2u << 20)) {
        ::madvise(ptr, size, MADV_HUGEPAGE);
    }
#endif
    return ptr;
}

void aligned_free_bytes(void* ptr) {
    std::free(ptr);
}

namespace os {

LargePageAlloc alloc_large_pages_or_4k(size_t bytes, size_t max_bytes, bool prefer_large) {
    if (bytes == 0 || bytes > max_bytes) return {};
    const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096);
    const size_t align = (prefer_large && bytes >= (2u << 20)) ? (2u << 20) : page;
    const size_t rounded = (bytes + page - 1) & ~(page - 1);
    if (rounded < bytes || rounded > max_bytes) return {};
    void* p = aligned_alloc_bytes(align, rounded, prefer_large);
    if (!p) return {};
    return LargePageAlloc{p, rounded, 0, false};
}

void free_large_pages(const LargePageAlloc& alloc) {
    aligned_free_bytes(alloc.ptr);
}

} // namespace os

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

CpuFeatures detect_cpu_features() {
    CpuFeatures f {};
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        f.fma = (ecx & (1u << 12)) != 0;
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        f.avx2           = (ebx & (1u << 5))  != 0;
        f.avx512f        = (ebx & (1u << 16)) != 0;
        f.avx512dq       = (ebx & (1u << 17)) != 0;
        f.avx512bw       = (ebx & (1u << 30)) != 0;
        f.avx512vl       = (ebx & (1u << 31)) != 0;
        f.avx512vbmi     = (ecx & (1u << 1))  != 0;
        f.avx512vnni     = (ecx & (1u << 11)) != 0;
        f.avx512vpopcntdq = (ecx & (1u << 14)) != 0;
    }
    if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        f.avx512bf16     = (eax & (1u << 5))  != 0;
    }
#endif
    return f;
}

int logical_cpu_count() {
    unsigned n = std::thread::hardware_concurrency();
    return n ? static_cast<int>(n) : 1;
}

bool is_directory(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::vector<std::string> list_files_with_suffix(const std::string& dir, const std::string& suffix) {
    std::vector<std::string> out;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return out;
    while (struct dirent* ent = ::readdir(d)) {
        std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        if (name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            std::string full = dir;
            if (!full.empty() && full.back() != '/') full.push_back('/');
            full += name;
            struct stat st {};
            if (::stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                out.push_back(std::move(full));
            }
        }
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace dsv41

#endif // !_WIN32
