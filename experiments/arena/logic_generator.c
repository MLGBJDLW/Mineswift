/* Test-only driver for the external Mines generator. Link locally against
 * the pinned puzzle sources. This adapter contains no gameplay or artwork. */
#include <stdarg.h>
#include "mines.c"

void fatal(const char *message, ...) {
    va_list args;
    va_start(args, message);
    vfprintf(stderr, message, args);
    va_end(args);
    exit(3);
}

int main(void) {
    int w, h, mine_count, kind, degree, count, start;
    if (scanf("%d %d %d %d %d %d %d", &w, &h, &mine_count, &kind,
              &degree, &count, &start) != 7)
        return 2;
    if (w < 3 || h < 3 || w > 60 || h > 60 || w*h > 1024 ||
        count < 1 || count > 10000 || start < 0 || start > 19000000 ||
        degree < 1 || degree > 12 || mine_count < 1 ||
        mine_count >= w*h-degree || kind < 0 || kind > 3)
        return 2;
    struct grid_info graph = {0};
    graph.refcount = 1;
    graph.type = kind == 0 ? MINES_GRID_SQUARE :
                 kind == 1 ? MINES_GRID_HONEYCOMB :
                 kind == 2 ? MINES_GRID_TRIANGULAR : MINES_GRID_SQUARE_CYCLIC;
    graph.ntiles = w*h;
    graph.nsize = degree;
    graph.neighbours = snewn(graph.ntiles*degree, int);
    for (int t = 0; t < graph.ntiles; t++) {
        for (int k = 0; k < degree; k++) {
            int v;
            if (scanf("%d", &v) != 1 || v < -1 || v >= graph.ntiles || v == t)
                return 2;
            graph.neighbours[t*degree+k] = v;
        }
    }
    for (int t = 0; t < graph.ntiles; t++) {
        for (int k = 0; k < degree; k++) {
            int v = graph.neighbours[t*degree+k];
            if (v >= 0 && !is_neighbour_of(&graph, v, t))
                return 2;
        }
    }
    for (int i=0; i<count; i++) {
        char seed[32];
        int first, nominal = 0;
        int length = snprintf(seed, sizeof(seed), "%d", start+i);
        random_state *rs = random_new(seed,length);
        if (kind == 0) {
            int x = random_upto(rs,w);
            first = x + w*random_upto(rs,h);
        } else {
            first = random_upto(rs,w*h);
        }
        bool *layout = minegen(&graph,w,h,false,mine_count,first,true,rs,&nominal);
        if (!layout || nominal != mine_count || layout[first])
            return 4;
        printf("%d,%d",start+i,first);
        for (int k = 0; k < w*h; k++)
            if (layout[k]) printf(",%d",k);
        printf("\n");
        fflush(stdout);
        sfree(layout);
        random_free(rs);
    }
    sfree(graph.neighbours);
    return 0;
}
