#include "files.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qx {
namespace {
[[noreturn]] void fail(const std::string& what) {
#ifdef _WIN32
    throw std::system_error(int(GetLastError()), std::system_category(), what);
#else
    throw std::system_error(errno, std::system_category(), what);
#endif
}
} // namespace

File::File(const std::filesystem::path& path) {
#ifdef _WIN32
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    LARGE_INTEGER size{};
    if (file_ == INVALID_HANDLE_VALUE || !GetFileSizeEx(file_, &size)) {
        file_ = nullptr;
        fail("cannot open " + path.string());
    }
    size_ = std::uint64_t(size.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd_ < 0 || ::fstat(fd_, &st) != 0) {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        fail("cannot open " + path.string());
    }
    size_ = std::uint64_t(st.st_size);
#endif
}
File::~File() {
#ifdef _WIN32
    if (view_) UnmapViewOfFile(view_);
    if (mapping_) CloseHandle(mapping_);
    if (file_) CloseHandle(file_);
#else
    if (view_) ::munmap(const_cast<std::uint8_t*>(view_), std::size_t(size_));
    if (fd_ >= 0) ::close(fd_);
#endif
}
void File::read(void* to, std::uint64_t at, std::size_t bytes) const {
#ifdef _WIN32
    // The handle is asynchronous, so reads of several threads run side by side.
    struct Event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { CloseHandle(h); }
    };
    thread_local const Event done;
    for (auto* p = static_cast<std::uint8_t*>(to); bytes;) {
        OVERLAPPED o{};
        o.Offset = DWORD(at);
        o.OffsetHigh = DWORD(at >> 32);
        o.hEvent = done.h;
        DWORD got = 0;
        const auto part = DWORD(std::min<std::size_t>(bytes, 64u << 20));
        if (!ReadFile(file_, p, part, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) fail("cannot read the model");
        if (!GetOverlappedResult(file_, &o, &got, TRUE) || !got) fail("cannot read the model");
        p += got;
        at += got;
        bytes -= got;
    }
#else
    for (auto* p = static_cast<std::uint8_t*>(to); bytes;) {
        const ssize_t got = ::pread(fd_, p, bytes, static_cast<off_t>(at));
        if (got < 0) {
            if (errno == EINTR) continue;
            fail("cannot read the model");
        }
        if (got == 0) throw std::runtime_error("unexpected end of model file");
        p += got;
        at += std::uint64_t(got);
        bytes -= std::size_t(got);
    }
#endif
}
const std::uint8_t* File::map() {
    if (!view_) {
#ifdef _WIN32
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_) view_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!view_) fail("cannot map the model");
#else
        void* v = ::mmap(nullptr, std::size_t(size_), PROT_READ, MAP_SHARED, fd_, 0);
        if (v == MAP_FAILED) fail("cannot map the model");
        view_ = static_cast<const std::uint8_t*>(v);
#endif
    }
    return view_;
}

Crew::Crew(unsigned threads) {
    for (unsigned t = 0; t < threads; ++t) threads_.emplace_back([this] { work(); });
}
Crew::~Crew() {
    stop_ = true;
    ++round_;
    round_.notify_all();
    for (auto& t : threads_) t.join();
}
void Crew::take() {
    try {
        for (std::size_t i; (i = next_++) < count_;) (*job_)(i);
    } catch (...) {
        const std::lock_guard hold(guard_);
        if (!error_) error_ = std::current_exception();
        next_ = count_;
    }
}
void Crew::work() {
    for (unsigned seen = 0;;) {
        round_.wait(seen);
        seen = round_;
        if (stop_) return;
        take();
        if (--busy_ == 0) busy_.notify_one();
    }
}
void Crew::run(std::size_t count, const std::function<void(std::size_t)>& job) {
    if (!count) return;
    if (count > 1 && !threads_.empty()) {
        count_ = count;
        job_ = &job;
        next_ = 0;
        busy_ = unsigned(threads_.size());
        ++round_;
        round_.notify_all();
        take();
        for (unsigned left; (left = busy_);) busy_.wait(left);
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    } else
        for (std::size_t i = 0; i < count; ++i) job(i);
}
void parallel(std::size_t count, unsigned threads, const std::function<void(std::size_t)>& job) {
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex guard;
    const auto work = [&] {
        try {
            for (std::size_t i; (i = next++) < count;) job(i);
        } catch (...) {
            std::lock_guard hold(guard);
            if (!error) error = std::current_exception();
            next = count;
        }
    };
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 1; t < std::min<std::size_t>(threads, count); ++t) pool.emplace_back(work);
        work();
    }
    if (error) std::rethrow_exception(error);
}
void read_ahead(std::span<const std::span<const std::uint8_t>> ranges) {
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> list;
    for (const auto r : ranges) list.push_back({const_cast<std::uint8_t*>(r.data()), r.size()});
    if (!list.empty()) (void)PrefetchVirtualMemory(GetCurrentProcess(), list.size(), list.data(), 0);
#else
    const std::uintptr_t page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096);
    for (const auto r : ranges) {
        if (r.empty()) continue;
        const auto start = reinterpret_cast<std::uintptr_t>(r.data()) & ~(page - 1);
        const auto end = reinterpret_cast<std::uintptr_t>(r.data() + r.size());
        (void)::madvise(reinterpret_cast<void*>(start), end - start, MADV_WILLNEED);
    }
#endif
}
} // namespace qx
