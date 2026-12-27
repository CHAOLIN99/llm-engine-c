#ifndef MODEL_H
#define MODEL_H

#include "file.h"
#include "kernels.h"

// Weights point into the memory-mapped file. Per-layer weights hold all layers back to back.
struct model {
    int bits; // of each weight in a matrix
    int dim, hidden, layers, heads, kv_heads, vocab, context;

    struct matrix embedding;      // [vocab][dim]
    const float *attention_norm;  // [layers][dim]
    struct matrix query;          // [layers][dim][dim]
    struct matrix key;            // [layers][kv_heads * head size][dim]
    struct matrix value;          // [layers][kv_heads * head size][dim]
    struct matrix attention_out;  // [layers][dim][dim]
    const float *hidden_norm;     // [layers][dim]
    struct matrix gate;           // [layers][hidden][dim]
    struct matrix down;           // [layers][dim][hidden]
    struct matrix up;             // [layers][hidden][dim]
    const float *final_norm;      // [dim]
    struct matrix output;         // [vocab][dim]; the embedding when the file has no separate one

    struct file file;
};

// Returns NULL, or what is wrong with the file. Close the model only after success.
const char *model_open(struct model *m, const char *path);
void model_close(struct model *m);

#endif
