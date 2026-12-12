// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Scoped virtual-clock interposition compiled ONLY inside libsim_ccat.so
// (via -Wl,--wrap=gettimeofday -Wl,-Bsymbolic) so CauchyCaterpillar's
// GetTimeUsec() timestamps follow the simulator's deterministic virtual clock
// instead of host wall-clock speed (accelerated == realtime bit-for-bit).

#include <cstdint>
#include <sys/time.h>

namespace {
thread_local bool g_virtual_clock_active = false;
thread_local uint64_t g_virtual_clock_us = 0u;
}  // namespace

extern "C" {

int __real_gettimeofday(struct timeval* tv, void* tz);

void ccat_sim_set_virtual_time_us(uint64_t now_us) {
    g_virtual_clock_active = true;
    g_virtual_clock_us = now_us;
}

void ccat_sim_use_wall_clock(void) {
    g_virtual_clock_active = false;
}

int __wrap_gettimeofday(struct timeval* tv, void* tz) {
    if (g_virtual_clock_active) {
        if (tv != nullptr) {
            tv->tv_sec = static_cast<time_t>(g_virtual_clock_us / 1000000ULL);
            tv->tv_usec = static_cast<suseconds_t>(g_virtual_clock_us % 1000000ULL);
        }
        return 0;
    }
    return __real_gettimeofday(tv, tz);
}

}  // extern "C"
