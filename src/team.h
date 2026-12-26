#ifndef TEAM_H
#define TEAM_H

// Threads that multiply together. Only the thread that opened the team may use it.
struct team;

// `kernel` is a name for matvec_named. The caller counts as one of the threads.
// Returns NULL when there is no such kernel, or not enough memory or threads.
struct team *team_open(const char *kernel, int threads);
void team_close(struct team *team);

// out[rows] = w[rows][cols] * x[cols], with w stored row by row.
void team_multiply(struct team *team, float *out, const float *w, const float *x, int rows, int cols);

#endif
