#pragma once
#include <iostream>
#include <iomanip>
#include <sstream>
namespace sceneio {
inline void progress(const char *method, const char *stage, unsigned long long step,
                     unsigned long long planned, double time, double duration,
                     bool adaptive = false) {
    std::ostringstream out;
    out << method << " | " << stage << " | step " << step << "/" << planned;
    if (adaptive)
        out << " planned (adaptive)";
    out << " | time " << std::fixed << std::setprecision(3) << time << "/" << duration << " s | "
        << std::setprecision(1) << 100 * time / duration << "%";
    std::cout << out.str() << std::endl;
}
} // namespace sceneio
