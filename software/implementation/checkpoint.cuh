#pragma once
// Same-executable restart format. No CUDA or file work occurs in the console handler.
#include <filesystem>
#include <cstdint>
namespace checkpoint {
volatile LONG requested = 0;
BOOL WINAPI handler(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) {
        InterlockedExchange(&requested, 1);
        return TRUE;
    }
    return FALSE;
}
bool resuming = false;
int savedStep = 0;
std::vector<std::string> arguments;
std::vector<char *> pointers;
std::istringstream restored;
uint64_t executableHash = 0;
// The OS releases this exclusive handle even on forced termination. The small
// lock file may remain, but its existence alone never blocks a later resume.
HANDLE runLock = INVALID_HANDLE_VALUE;
uint64_t hashBytes(const char *data, size_t size, uint64_t h = 14695981039346656037ull) {
    for (size_t i = 0; i < size; i++) {
        h ^= static_cast<unsigned char>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}
uint64_t hashFile(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot hash restart dependency: " + path);
    char block[65536];
    uint64_t h = 14695981039346656037ull;
    while (in) {
        in.read(block, sizeof(block));
        h = hashBytes(block, size_t(in.gcount()), h);
    }
    if (!in.eof())
        throw std::runtime_error("Restart dependency read failed");
    return h;
}
template <class T> void put(std::ostream &out, const T &value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}
template <class T> void get(std::istream &in, T &value) {
    in.read(reinterpret_cast<char *>(&value), sizeof(T));
    if (!in)
        throw std::runtime_error("Truncated checkpoint");
}
void putString(std::ostream &out, const std::string &value) {
    put(out, uint64_t(value.size()));
    out.write(value.data(), value.size());
}
std::string getString(std::istream &in) {
    uint64_t n;
    get(in, n);
    if (n > 1048576)
        throw std::runtime_error("Invalid checkpoint string");
    std::string s(size_t(n), '\0');
    in.read(s.data(), n);
    if (!in)
        throw std::runtime_error("Truncated checkpoint string");
    return s;
}
template <class T> void buffer(std::ostream &out, const Buffer<T> &b) {
    put(out, uint64_t(b.n));
    if (b.n) {
        auto v = b.download();
        out.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    }
}
template <class T> void buffer(std::istream &in, Buffer<T> &b) {
    uint64_t n;
    get(in, n);
    if (n != b.n)
        throw std::runtime_error("Checkpoint buffer shape mismatch");
    if (n) {
        std::vector<T> v(n);
        in.read(reinterpret_cast<char *>(v.data()), n * sizeof(T));
        if (!in)
            throw std::runtime_error("Truncated checkpoint buffer");
        b.upload(v);
    }
}
void solver(std::ostream &out, Solver &s) {
    buffer(out, s.particles);
    buffer(out, s.wallHistory);
    buffer(out, s.heatTotals);
    buffer(out, s.floorTotals);
    buffer(out, s.objectTotals);
    put(out, s.regionInitialized);
    put(out, s.regionCount);
    put(out, s.maxRegionCount);
    put(out, s.splitSteps);
    put(out, uint64_t(s.regionMembership.size()));
    for (const auto &ids : s.regionMembership) {
        put(out, uint64_t(ids.size()));
        for (int id : ids)
            put(out, id);
    }
    put(out, s.completed);
    put(out, s.wallSeconds);
    put(out, s.gpuMs);
    put(out, s.wallIterations);
    put(out, s.wallResidualMax);
    put(out, s.contactIterations);
    put(out, s.contactRefinements);
    put(out, s.contactError);
    put(out, s.shearInfo);
    put(out, s.pressureInfo);
    put(out, s.heatInfo);
    put(out, s.mixedSteps);
    put(out, s.mixedRatioMax);
    put(out, s.mixedContactMax);
    put(out, s.coupledIterations);
    put(out, s.coupledResidual);
    put(out, s.primalFallbackCalls);
}
void solver(std::istream &in, Solver &s) {
    buffer(in, s.particles);
    buffer(in, s.wallHistory);
    buffer(in, s.heatTotals);
    buffer(in, s.floorTotals);
    buffer(in, s.objectTotals);
    get(in, s.regionInitialized);
    get(in, s.regionCount);
    get(in, s.maxRegionCount);
    get(in, s.splitSteps);
    uint64_t regions;
    get(in, regions);
    if (regions > 2 || regions != uint64_t(s.regionCount))
        throw std::runtime_error("Invalid persistent region count");
    s.regionMembership.clear();
    s.regionMaps.clear();
    s.regionSolvers.clear();
    std::vector<int> seen(s.count, 0);
    for (uint64_t k = 0; k < regions; k++) {
        uint64_t n;
        get(in, n);
        if (n < 1 || n > uint64_t(s.count))
            throw std::runtime_error("Invalid persistent region size");
        std::vector<int> ids(n);
        for (int &id : ids) {
            get(in, id);
            if (id < 0 || id >= s.count || seen[id]++)
                throw std::runtime_error("Invalid persistent region membership");
        }
        s.regionMembership.push_back(std::move(ids));
    }
    if (!s.regionInitialized || std::any_of(seen.begin(), seen.end(), [](int n) { return n != 1; }))
        throw std::runtime_error("Incomplete persistent checkpoint regions");
    if (s.regionCount > 1) {
        auto state = s.particles.download();
        for (auto &ids : s.regionMembership) {
            std::vector<Particle> subset;
            for (int id : ids)
                subset.push_back(state[id]);
            auto w = std::make_unique<Solver>(s.c, subset);
            w->diagnosticPrefix = s.diagnosticPrefix + ".region-" + std::to_string(ids.front());
            auto map = std::make_unique<Buffer<int>>(ids.size());
            map->upload(ids);
            s.regionMaps.push_back(std::move(map));
            s.regionSolvers.push_back(std::move(w));
        }
    }
    get(in, s.completed);
    get(in, s.wallSeconds);
    get(in, s.gpuMs);
    get(in, s.wallIterations);
    get(in, s.wallResidualMax);
    get(in, s.contactIterations);
    get(in, s.contactRefinements);
    get(in, s.contactError);
    get(in, s.shearInfo);
    get(in, s.pressureInfo);
    get(in, s.heatInfo);
    get(in, s.mixedSteps);
    get(in, s.mixedRatioMax);
    get(in, s.mixedContactMax);
    get(in, s.coupledIterations);
    get(in, s.coupledResidual);
    get(in, s.primalFallbackCalls);
    if (s.completed != savedStep)
        throw std::runtime_error("Checkpoint step mismatch");
}
void replace(const std::string &from, const std::string &to) {
    if (!MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Checkpoint rename failed: " + std::to_string(GetLastError()));
}
std::string quote(const std::string &s) {
    std::string q = "\"";
    for (unsigned char c : s) {
        if (c == '\\' || c == '\"') {
            q += '\\';
            q += char(c);
        } else if (c < 32)
            throw std::runtime_error("Control character in restart path");
        else
            q += char(c);
    }
    return q + '\"';
}
void init(int &argc, char **&argv) {
    if (!SetConsoleCtrlHandler(handler, TRUE))
        throw std::runtime_error("Cannot install Ctrl+C handler");
    char exe[32768];
    DWORD length = GetModuleFileNameA(nullptr, exe, sizeof(exe));
    if (!length || length >= sizeof(exe))
        throw std::runtime_error("Cannot locate executable");
    executableHash = hashFile(exe);
    if (argc == 3 && std::string(argv[1]) == "--resume") {
        std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Checkpoint not found");
        auto length = file.tellg();
        if (length < 32 || length > std::streamoff(1024ll * 1024 * 1024))
            throw std::runtime_error("Invalid checkpoint size");
        file.seekg(0);
        std::string bytes(size_t(length), '\0');
        file.read(bytes.data(), bytes.size());
        if (!file)
            throw std::runtime_error("Cannot read checkpoint");
        uint64_t stored;
        memcpy(&stored, bytes.data() + bytes.size() - 8, 8);
        if (stored != hashBytes(bytes.data(), bytes.size() - 8))
            throw std::runtime_error("Checkpoint checksum mismatch");
        bytes.resize(bytes.size() - 8);
        restored.str(bytes);
        if (getString(restored) != "CAPSTONE_RESTART_1")
            throw std::runtime_error("Unsupported checkpoint version");
        uint64_t exeHash, inputHash, rawHash, rawSize;
        get(restored, exeHash);
        if (exeHash != executableHash)
            throw std::runtime_error(
                "Checkpoint requires the identical executable; do not rebuild before resuming");
        int n;
        get(restored, n);
        if (n < 6 || n > 11)
            throw std::runtime_error("Invalid checkpoint argument count");
        for (int i = 0; i < n; i++)
            arguments.push_back(getString(restored));
        get(restored, savedStep);
        get(restored, inputHash);
        get(restored, rawHash);
        get(restored, rawSize);
        if (savedStep < 1 || savedStep >= std::stoi(arguments[3]))
            throw std::runtime_error("Invalid checkpoint step");
        if (hashFile(arguments[1]) != inputHash)
            throw std::runtime_error("Original native input changed since checkpoint");
        const auto raw = arguments[2] + ".bin";
        if (std::filesystem::file_size(raw) != rawSize || hashFile(raw) != rawHash)
            throw std::runtime_error(
                "Raw output differs from checkpoint; refusing to truncate or overwrite results");
        if (std::filesystem::exists(arguments[2] + ".json"))
            throw std::runtime_error("Stage already has a final report; refusing duplicate resume");
        resuming = true;
    } else {
        for (int i = 0; i < argc; i++)
            arguments.emplace_back(argv[i]);
        if (argc >= 6) {
            arguments[1] = std::filesystem::absolute(arguments[1]).string();
            arguments[2] = std::filesystem::absolute(arguments[2]).string();
        }
    }
    if (arguments.size() >= 6) {
        runLock = CreateFileA((arguments[2] + ".run.lock").c_str(), GENERIC_WRITE, 0, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (runLock == INVALID_HANDLE_VALUE)
            throw std::runtime_error(
                "Cannot acquire run lock; another process may be using this stage");
    }
    pointers.clear();
    for (auto &s : arguments)
        pointers.push_back(s.data());
    argc = int(pointers.size());
    argv = pointers.data();
}
void finishRestore() {
    if (restored.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Unexpected checkpoint payload");
}
void save(std::ofstream &raw, int step, const std::function<void(std::ostream &)> &state) {
    CHECK(cudaDeviceSynchronize());
    raw.flush();
    if (!raw)
        throw std::runtime_error("Cannot flush snapshots before checkpoint");
    const auto prefix = arguments[2], path = prefix + ".checkpoint";
    std::ostringstream out(std::ios::binary | std::ios::out);
    putString(out, "CAPSTONE_RESTART_1");
    put(out, executableHash);
    put(out, int(arguments.size()));
    for (auto &arg : arguments)
        putString(out, arg);
    put(out, step);
    put(out, hashFile(arguments[1]));
    put(out, hashFile(prefix + ".bin"));
    put(out, uint64_t(std::filesystem::file_size(prefix + ".bin")));
    state(out);
    auto bytes = out.str();
    auto checksum = hashBytes(bytes.data(), bytes.size());
    std::ofstream file(path + ".tmp", std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), bytes.size());
    put(file, checksum);
    file.flush();
    if (!file)
        throw std::runtime_error("Checkpoint write failed; do not close yet");
    file.close();
    if (!file)
        throw std::runtime_error("Checkpoint close failed");
    if (std::filesystem::exists(path) &&
        !CopyFileA(path.c_str(), (path + ".previous").c_str(), FALSE))
        throw std::runtime_error("Cannot preserve previous checkpoint");
    replace(path + ".tmp", path);
    std::ofstream info(path + ".json.tmp");
    info << "{\"status\":\"paused\",\"step\":" << step << ",\"arguments\":[";
    for (size_t i = 0; i < arguments.size(); i++) {
        if (i)
            info << ',';
        info << quote(arguments[i]);
    }
    info << "]}\n";
    info.close();
    if (!info)
        throw std::runtime_error("Checkpoint metadata write failed");
    replace(path + ".json.tmp", path + ".json");
    std::cout << "Checkpoint saved; safe to close. Step " << step << ". File: " << path
              << std::endl;
}
void finished() {
    const auto path = arguments[2] + ".checkpoint";
    if (std::filesystem::exists(path))
        replace(path, path + ".completed");
}
} // namespace checkpoint
