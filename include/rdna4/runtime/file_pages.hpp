#pragma once
// A mapped model file counts as RAM in use for every page that was ever read, also when the data is in VRAM or in a pinned copy
// by now. Windows then takes memory from other programs before it takes those pages.
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace rdna4::runtime {
// Gives the pages up. They stay in the file cache as long as nobody needs the RAM, and can be read again at any time.
inline void release_pages(const void* data, std::size_t bytes) noexcept {
    if (!data || !bytes) return;
#ifdef _WIN32
    (void)VirtualUnlock(const_cast<void*>(data), bytes); // Pages that are not locked leave the working set. It "fails" then.
#else
    const auto page = std::uintptr_t(sysconf(_SC_PAGESIZE)), at = std::uintptr_t(data);
    const auto first = (at + page - 1) / page * page, last = (at + bytes) / page * page;
    if (last > first) (void)madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
#endif
}
} // namespace rdna4::runtime
