#include "compiler/kernel_cache.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

namespace sre
{
    namespace fs = std::filesystem;

    namespace
    {
        constexpr const char *kExtension = ".kernels";

        // Persistent on-disk cache keys use 64-bit FNV-1a because std::hash is not deterministic across processes.
        class Fingerprint
        {
        public:
            Fingerprint &add(const std::string &text)
            {
                for (unsigned char c : text) hash_ = (hash_ ^ c) * 0x100000001b3ull;
                return *this;
            }
            std::string hex() const
            {
                char digits[17];
                std::snprintf(digits, sizeof(digits), "%016llx", (unsigned long long)hash_);
                return digits;
            }

        private:
            std::uint64_t hash_ = 0xcbf29ce484222325ull;
        };

        std::string contents(const fs::path &path)
        {
            std::ifstream file(path, std::ios::binary);
            return {std::istreambuf_iterator<char>(file), {}};
        }

        std::vector<fs::path> headers(const fs::path &directory)
        {
            std::vector<fs::path> paths;
            for (const fs::directory_entry &entry : fs::recursive_directory_iterator(directory))
                if (entry.is_regular_file()) paths.push_back(entry.path());
            std::sort(paths.begin(), paths.end());
            return paths;
        }
    } // namespace

    KernelCache::KernelCache(const fs::path &root, const std::string &source, const CompilerTarget &target)
    {
        Fingerprint fingerprint;
        fingerprint.add(source)
            .add(std::to_string(target.compute_capability))
            .add(std::to_string(runtimeCompilerVersion()));
        for (const std::string &directory : target.include_directories)
            for (const fs::path &path : headers(directory)) fingerprint.add(contents(path));
        folder_ = root / fingerprint.hex();
    }

    std::vector<CompiledKernels> KernelCache::load() const
    {
        std::vector<CompiledKernels> stored;
        if (!fs::exists(folder_)) return stored;
        for (const fs::directory_entry &entry : fs::directory_iterator(folder_))
        {
            if (entry.path().extension() != kExtension) continue;
            std::istringstream file(contents(entry.path()));
            std::string line;
            std::getline(file, line);
            CompiledKernels kernels;
            kernels.names.resize(std::stoul(line));
            for (NamedKernel &kernel : kernels.names)
            {
                std::getline(file, kernel.expression);
                std::getline(file, kernel.symbol);
            }
            kernels.image.assign(std::istreambuf_iterator<char>(file), {});
            stored.push_back(std::move(kernels));
        }
        return stored;
    }

    // Writing to a PID-suffixed temporary file before atomic rename prevents concurrent processes from reading
    // partially written cubins.
    void KernelCache::store(const CompiledKernels &kernels) const
    {
        fs::create_directories(folder_);
        Fingerprint names;
        for (const NamedKernel &kernel : kernels.names) names.add(kernel.expression);
        const fs::path path = folder_ / (names.hex() + kExtension),
                       partial = path.string() + "." + std::to_string(getpid());
        {
            std::ofstream file(partial, std::ios::binary);
            file << kernels.names.size() << '\n';
            for (const NamedKernel &kernel : kernels.names) file << kernel.expression << '\n' << kernel.symbol << '\n';
            file << kernels.image;
        }
        fs::rename(partial, path);
    }
} // namespace sre
