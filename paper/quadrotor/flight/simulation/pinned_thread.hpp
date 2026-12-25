#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include <pthread.h>
#include <sched.h>

namespace flight
{
    inline void pinThisThread(std::optional<int> cpu)
    {
        if (!cpu) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(*cpu, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
            throw std::runtime_error("cannot pin a thread to processor " + std::to_string(*cpu));
    }
} // namespace flight
