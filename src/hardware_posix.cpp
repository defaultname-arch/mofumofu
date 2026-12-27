#include <rdna4/hardware.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <sys/sysinfo.h>
#endif

#if defined(RDNA4_HARDWARE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace rdna4 {
namespace {
namespace fs = std::filesystem;

std::string trim(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    return trim(line);
}

bool read_u64(const fs::path& path, std::uint64_t& out) {
    const auto text = read_text(path);
    if (text.empty()) return false;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
    return ec == std::errc{} && end == text.data() + text.size();
}

// Parses a Linux sysfs CPU list such as "0-7,16-23" into sorted unique logical IDs.
std::vector<unsigned> parse_cpu_list(std::string_view text) {
    std::vector<unsigned> ids;
    while (!text.empty()) {
        const auto comma = text.find(',');
        auto part = text.substr(0, comma);
        if (comma == std::string_view::npos) text = {};
        else text.remove_prefix(comma + 1);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.remove_prefix(1);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.remove_suffix(1);
        if (part.empty()) continue;
        const auto dash = part.find('-');
        unsigned lo = 0, hi = 0;
        if (dash == std::string_view::npos) {
            const auto [e, ec] = std::from_chars(part.data(), part.data() + part.size(), lo);
            if (ec != std::errc{} || e != part.data() + part.size()) continue;
            hi = lo;
        } else {
            const auto a = part.substr(0, dash);
            const auto b = part.substr(dash + 1);
            const auto [e1, ec1] = std::from_chars(a.data(), a.data() + a.size(), lo);
            const auto [e2, ec2] = std::from_chars(b.data(), b.data() + b.size(), hi);
            if (ec1 != std::errc{} || e1 != a.data() + a.size() ||
                ec2 != std::errc{} || e2 != b.data() + b.size() || hi < lo) continue;
        }
        for (unsigned id = lo; id <= hi && id < 4096; ++id) ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

CpuTopology read_linux_topology() {
    CpuTopology topo{};
#ifdef __linux__
    const fs::path cpu_root = "/sys/devices/system/cpu";
    auto online = parse_cpu_list(read_text(cpu_root / "online"));
    if (online.empty()) {
        const unsigned n = std::thread::hardware_concurrency();
        for (unsigned i = 0; i < n; ++i) online.push_back(i);
    }
    if (online.empty()) return topo;

    // Intersect with the process affinity mask (taskset, numactl, cgroup cpuset).
    const unsigned max_id = online.back();
    const std::size_t set_cpus = std::max<std::size_t>(max_id + 1, 1024);
    if (cpu_set_t* mask = CPU_ALLOC(set_cpus)) {
        const std::size_t set_bytes = CPU_ALLOC_SIZE(set_cpus);
        CPU_ZERO_S(set_bytes, mask);
        if (::sched_getaffinity(0, set_bytes, mask) == 0) {
            std::vector<unsigned> allowed;
            allowed.reserve(online.size());
            for (unsigned id : online) {
                if (CPU_ISSET_S(id, set_bytes, mask)) allowed.push_back(id);
            }
            if (!allowed.empty()) online = std::move(allowed);
        }
        CPU_FREE(mask);
    }

    // Optional Intel hybrid P/E detection via PMU cpu lists.
    std::set<unsigned> p_set, e_set;
    if (const auto s = read_text("/sys/devices/cpu_core/cpus"); !s.empty()) {
        for (unsigned id : parse_cpu_list(s)) p_set.insert(id);
    }
    if (const auto s = read_text("/sys/devices/cpu_atom/cpus"); !s.empty()) {
        for (unsigned id : parse_cpu_list(s)) e_set.insert(id);
    }
    const bool hybrid = !p_set.empty() && !e_set.empty();

    std::map<std::vector<unsigned>, std::uint8_t> l3_groups;
    std::map<unsigned, std::uint8_t> cpu_l3;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint32_t> phys_index;
    std::map<std::uint32_t, bool> phys_seen;
    std::vector<std::uint8_t> phys_class;

    for (unsigned id : online) {
        const fs::path base = cpu_root / ("cpu" + std::to_string(id));
        std::uint64_t pkg = 0, core = id;
        (void)read_u64(base / "topology" / "physical_package_id", pkg);
        (void)read_u64(base / "topology" / "core_id", core);

        std::uint8_t l3_domain = 255;
        std::error_code ec;
        const fs::path cache_dir = base / "cache";
        if (fs::is_directory(cache_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(cache_dir, ec)) {
                if (!entry.is_directory()) continue;
                std::uint64_t level = 0;
                if (!read_u64(entry.path() / "level", level) || level != 3) continue;
                const auto type = read_text(entry.path() / "type");
                if (type != "Unified") continue;
                auto members = parse_cpu_list(read_text(entry.path() / "shared_cpu_list"));
                if (members.empty()) continue;
                auto it = l3_groups.find(members);
                if (it == l3_groups.end() && l3_groups.size() < 254) {
                    const auto dom = static_cast<std::uint8_t>(l3_groups.size());
                    it = l3_groups.emplace(std::move(members), dom).first;
                }
                if (it != l3_groups.end()) {
                    l3_domain = it->second;
                    break;
                }
            }
        }
        cpu_l3[id] = l3_domain;

        const auto key = std::make_pair(pkg, core);
        auto [pit, inserted] = phys_index.emplace(key, static_cast<std::uint32_t>(phys_class.size()));
        const std::uint8_t eff = hybrid ? (p_set.count(id) ? 1 : 0) : 0;
        if (inserted) phys_class.push_back(eff);

        CoreInfo info{};
        info.group = 0;
        info.logical = id;
        info.physical = pit->second;
        info.efficiency_class = eff;
        info.l3_domain = l3_domain;
        info.smt_sibling = phys_seen[pit->second];
        phys_seen[pit->second] = true;
        topo.cores.push_back(info);
    }

    topo.logical = static_cast<unsigned>(topo.cores.size());
    topo.physical = static_cast<unsigned>(phys_class.size());
    topo.l3_domains = static_cast<unsigned>(l3_groups.size());
    if (!phys_class.empty()) {
        const auto fastest = *std::max_element(phys_class.begin(), phys_class.end());
        topo.p_cores = static_cast<unsigned>(std::count(phys_class.begin(), phys_class.end(), fastest));
        topo.e_cores = topo.physical - topo.p_cores;
    }
    std::sort(topo.cores.begin(), topo.cores.end(), [](const CoreInfo& a, const CoreInfo& b) {
        return std::tie(a.group, a.logical) < std::tie(b.group, b.logical);
    });
#else
    const unsigned n = std::thread::hardware_concurrency();
    topo.logical = topo.physical = topo.p_cores = n;
    for (unsigned i = 0; i < n; ++i) {
        CoreInfo info{};
        info.logical = i;
        info.physical = i;
        topo.cores.push_back(info);
    }
#endif
    return topo;
}

void read_linux_memory(HardwareProfile& profile) {
#ifdef __linux__
    std::ifstream in("/proc/meminfo");
    std::uint64_t mem_total = 0, mem_avail = 0, mem_free = 0, buffers = 0, cached = 0;
    std::uint64_t commit_limit = 0, committed_as = 0;
    bool has_avail = false, has_commit = false;
    std::string line;
    while (std::getline(in, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string_view key(line.data(), colon);
        std::size_t pos = colon + 1;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        std::uint64_t kib = 0;
        const auto [end, ec] = std::from_chars(line.data() + pos, line.data() + line.size(), kib);
        if (ec != std::errc{}) continue;
        const std::uint64_t bytes = kib * 1024ull;
        if (key == "MemTotal") mem_total = bytes;
        else if (key == "MemAvailable") { mem_avail = bytes; has_avail = true; }
        else if (key == "MemFree") mem_free = bytes;
        else if (key == "Buffers") buffers = bytes;
        else if (key == "Cached") cached = bytes;
        else if (key == "CommitLimit") { commit_limit = bytes; has_commit = true; }
        else if (key == "Committed_AS") committed_as = bytes;
    }
    if (mem_total) {
        profile.total_ram = mem_total;
        profile.installed_ram = mem_total;
        profile.available_ram = has_avail ? mem_avail : (mem_free + buffers + cached);
        // Only treat Linux CommitLimit as an allocation ceiling when strict overcommit (mode 2) is active.
        std::uint64_t overcommit = 0;
        if (has_commit && read_u64("/proc/sys/vm/overcommit_memory", overcommit) && overcommit == 2) {
            profile.commit_limit = commit_limit;
            profile.available_commit = commit_limit > committed_as ? commit_limit - committed_as : 0;
        }
        return;
    }
    struct sysinfo mem{};
    if (sysinfo(&mem) == 0) {
        profile.total_ram = Bytes(mem.totalram) * mem.mem_unit;
        profile.installed_ram = profile.total_ram;
        profile.available_ram = Bytes(mem.freeram) * mem.mem_unit;
    }
#else
    (void)profile;
#endif
}

#if defined(RDNA4_HARDWARE_HIP)
std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// A process that just exited keeps its VRAM for a while: the kernel tears its GPU memory down in the
// background, ~125 ms for 12 GiB, and may start that up to ~120 ms after waitpid() returned. Both
// hipMemGetInfo and sysfs count it as used meanwhile, so a back-to-back launch planned for a full GPU
// with 6-10 GiB missing (Gemma 4 26B fell to CPU experts, 193 -> 85 tok/s, on every other run).
// Once per GPU and process, when more than 1 GiB is in use, watch the sysfs counter for 200 ms and,
// while it keeps falling, wait until it has been steady for 40 ms (at most 2 s).
void wait_for_vram_release(const std::string& pci_bus) {
#ifdef __linux__
    using namespace std::chrono_literals;
    static std::mutex lock;
    static std::set<std::string> done;
    const std::lock_guard<std::mutex> guard(lock);
    if (pci_bus.empty() || !done.insert(pci_bus).second) return;
    const fs::path used_path = fs::path("/sys/bus/pci/devices") / to_lower_ascii(pci_bus) / "mem_info_vram_used";
    std::uint64_t used = 0;
    if (!read_u64(used_path, used) || used <= (std::uint64_t(1) << 30)) return;
    const auto start = std::chrono::steady_clock::now();
    auto steady_since = start;
    bool falling = false;
    for (;;) {
        std::this_thread::sleep_for(5ms);
        const auto now = std::chrono::steady_clock::now();
        std::uint64_t next = 0;
        if (!read_u64(used_path, next)) return;
        if (next + (std::uint64_t(16) << 20) < used) {
            falling = true;
            steady_since = now;
        }
        if (next < used) used = next;
        if (now - start >= 2s) return;
        if (falling ? now - steady_since >= 40ms : now - start >= 200ms) return;
    }
#else
    (void)pci_bus;
#endif
}

void query_sysfs_gpu(GpuInfo& gpu) {
#ifdef __linux__
    if (gpu.pci_bus.empty()) return;
    const fs::path dev_dir = fs::path("/sys/bus/pci/devices") / to_lower_ascii(gpu.pci_bus);
    std::error_code ec;
    if (!fs::is_directory(dev_dir, ec)) return;

    std::uint64_t vram_total = 0, vram_used = 0;
    if (read_u64(dev_dir / "mem_info_vram_total", vram_total) &&
        read_u64(dev_dir / "mem_info_vram_used", vram_used) && vram_total > 0) {
        const Bytes sysfs_free = vram_total > vram_used ? vram_total - vram_used : 0;
        if (!gpu.vram_free) gpu.vram_free = sysfs_free;
        else {
            // hipMemGetInfo misses graphics (non-KFD) buffers such as a desktop's framebuffers, which sysfs counts.
            // But sysfs keeps counting VRAM this process has already hipFree'd (released lazily, reusable at once),
            // so min(hip, sysfs) would shrink every later plan in the same process. Measure the graphics share
            // once per GPU, at the first query, and subtract that from the HIP figure afterwards.
            static std::mutex lock;
            static std::map<std::string, Bytes> graphics_share;
            const std::lock_guard<std::mutex> guard(lock);
            const auto [it, first] = graphics_share.try_emplace(
                gpu.pci_bus, gpu.vram_free > sysfs_free ? gpu.vram_free - sysfs_free : 0);
            (void)first;
            gpu.vram_free = gpu.vram_free > it->second ? gpu.vram_free - it->second : 0;
        }
    }

    // Check DRM connectors under /sys/bus/pci/devices/<pci>/drm/card*/card*-*/status.
    const fs::path drm_dir = dev_dir / "drm";
    if (fs::is_directory(drm_dir, ec)) {
        for (const auto& card : fs::directory_iterator(drm_dir, ec)) {
            if (!card.is_directory()) continue;
            const auto name = card.path().filename().string();
            if (!name.starts_with("card")) continue;
            gpu.display_known = true;
            for (const auto& conn : fs::directory_iterator(card.path(), ec)) {
                if (!conn.is_directory()) continue;
                const auto cname = conn.path().filename().string();
                if (!cname.starts_with(name + "-")) continue;
                if (read_text(conn.path() / "status") == "connected") {
                    gpu.drives_display = true;
                    break;
                }
            }
            if (gpu.drives_display) break;
        }
    }
#else
    (void)gpu;
#endif
}

void read_gpus(HardwareProfile& profile) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return;

    int drv = 0, rt = 0;
    (void)hipDriverGetVersion(&drv);
    (void)hipRuntimeGetVersion(&rt);
    std::uint64_t driver_ver = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(drv)) << 32) |
                               static_cast<std::uint32_t>(rt);
    if (!driver_ver) driver_ver = 1;

    struct RestoreDevice {
        int ordinal{-1};
        ~RestoreDevice() { if (ordinal >= 0) (void)hipSetDevice(ordinal); }
    } previous;
    if (hipGetDevice(&previous.ordinal) != hipSuccess) previous.ordinal = -1;

    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
        GpuInfo gpu{};
        gpu.arch = prop.gcnArchName;
        gpu.arch = gpu.arch.substr(0, gpu.arch.find(':'));
        if (gpu.arch != "gfx1200" && gpu.arch != "gfx1201") continue;
        gpu.hip_ordinal = i;
        gpu.name = prop.name;
        char bus[32]{};
        if (hipDeviceGetPCIBusId(bus, sizeof(bus), i) == hipSuccess) {
            gpu.pci_bus = to_lower_ascii(bus);
        } else if (prop.pciDomainID >= 0) {
            std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.0", unsigned(prop.pciDomainID),
                          unsigned(prop.pciBusID), unsigned(prop.pciDeviceID));
            gpu.pci_bus = bus;
        }
        gpu.vram_total = prop.totalGlobalMem;
        gpu.driver_version = driver_ver;
        wait_for_vram_release(gpu.pci_bus);
        if (hipSetDevice(i) == hipSuccess) {
            std::size_t free_bytes{}, total_bytes{};
            if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) gpu.vram_free = free_bytes;
        }
        query_sysfs_gpu(gpu);
        profile.gpus.push_back(std::move(gpu));
    }
}
#endif
} // namespace

HardwareProfile hardware() {
    HardwareProfile profile{};
    profile.cpu = detect_cpu();
    profile.topo = read_linux_topology();
    profile.threads = profile.topo.logical ? profile.topo.logical : std::thread::hardware_concurrency();
    read_linux_memory(profile);
#if defined(RDNA4_HARDWARE_HIP)
    read_gpus(profile);
#endif
    return profile;
}

} // namespace rdna4
