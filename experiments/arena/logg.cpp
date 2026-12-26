// Headless benchmark adapter for EdLogg/MineSweeper v1.2g.
// Link against a clean checkout's solver sources. No GUI, file dialogs or
// upstream game art enter the benchmark or the Mineswift distribution.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "stdafx.h"

int width = MAX_WIDTH, height = MAX_HEIGHT, minesStart = MAX_MINES;
int testing, saveGameTreeResults, saveSuperLocResults, useNewSuperLocMethod = -1;
U64 seed, saveSeed, startSeed;
char prefixString[MAX_PATH];
double guessThreshold = GUESS_THRESHOLD, clearMultiplier = CLEAR_MULTIPLIER;
double guess0Prob, guess1Prob, guess2Prob, gameTreeProb, superLocProb;
int maxHashUsed, maxHashHits;
bool topToBottomPriority = true, useSuperLocMultiplier = true;
bool saveSetResults, saveTiming, saveInteresting, saveGuess0Fails, saveGameTreeFails;
bool saveSuperLocFails, saveSuperLocMultiplierChanges;
FILE *testResults, *testAllResults, *gametreeResults, *superLocResults, *gametreeTimes;
bool SavePuzzle(char*,bool) { return false; }

static int public_clicks[MAX_WIDTH*MAX_HEIGHT], count_clicks;
void record_open(int x,int y) {
    if (x < 0 || y < 0 || x >= width || y >= height || count_clicks >= width*height)
        std::exit(8);
    public_clicks[count_clicks++] = y*width + x;
}

int main() {
    TimeInit();
    HashInit();
    maxSolutions = DEFAULT_SOLUTIONS;
    int key, w, h, first;
    while (std::scanf("%d,%d,%d,%d", &key, &w, &h, &first) == 4) {
        if (w != width || h != height || first < 0 || first >= w*h) return 2;
        for (int i=0; i<h; ++i) {
            std::fill_n(exposed[i],w,-1);
            std::fill_n(puzzle[i],w,0);
        }
        for (int n=0; n<minesStart; ++n) {
            int cell;
            if (std::scanf(",%d", &cell)!=1 || cell<0 || cell>=w*h || cell==first || puzzle[cell/w][cell%w])
                return 3;
            puzzle[cell/w][cell%w] = 1;
        }
        std::fill_n(rulesCount,MAX_RULES,0);
        mineCount = minesStart;
        remainingCount = w*h - minesStart;
        started = solving = true;
        cheating = automatic = backup = gameOver = false;
        guesses = listNext = 0;
        lastRuleUsed = bestx = besty = -1;
        prob = 1.;
        count_clicks = 0;
        Expose(first%w,first/w);
        int clicks = 0;
        for (int i=0; i<2*w*h && !gameOver; ++i) {
            // Automatic mode exposes deterministic cells immediately and
            // returns the selected guess as a pair of public coordinates.
            automatic = true;
            if (!MakeMove()) return 4;
            if (bestx >= 0 && !gameOver) {
                if (bestx >= w || besty < 0 || besty >= h || exposed[besty][bestx] >= 0 || clicks >= w*h) return 5;
                ++clicks;
                Expose(bestx,besty);
            }
        }
        if (!gameOver) return 6;
        const char* status = remainingCount == 0 ? "win" : lastRuleUsed <= DEDUCE ? "logic" : "guess";
        std::printf("%d,%s,%d,",key,status,clicks);
        for (int j=0;j<count_clicks;++j) std::printf("%s%d",j==0?"":" ",public_clicks[j]);
        std::putchar('\n');
    }
    return std::feof(stdin) ? 0 : 7;
}
