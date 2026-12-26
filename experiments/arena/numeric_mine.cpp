// A line contains only the visible digits. 9 means an unopened tile.
// Compile against the pinned MineSolver.h. No external files are shipped.
#include <cmath>
#include <iostream>
#include <string>
#include "MineSolver.h"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    constexpr int height = 16, width = 30;
    MineSolver agent(height, width, 99);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() != height * width) return 2;
        std::vector<std::vector<int>> cells(height, std::vector<int>(width));
        for (int i = 0; i < height * width; ++i) {
            const int label = line[i] - '0';
            if (label < 0 || label > 9) return 3;
            cells[i / width][i % width] = label == 9 ? -1 : label;
        }
        std::vector<std::pair<int,int>> selected;
        const bool confident = agent.GetCLKPoints(cells, selected);
        std::cout << (confident ? 0 : 1);
        for (const auto &p : selected) {
            if (p.first < 0 || p.second < 0 || p.first >= height || p.second >= width)
                return 4;
            std::cout << ' ' << p.first * width + p.second;
        }
        std::cout << '\n' << std::flush;
    }
}
