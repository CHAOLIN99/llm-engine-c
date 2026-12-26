#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

// Weights point into the memory-mapped file. Per-layer weights hold all layers back to back.
struct model {
    int dim, hidden, layers, heads, kv_heads, vocab, context;

    const float *embedding;      // [vocab][dim]
    const float *attention_norm; // [layers][dim]
    const float *query;          // [layers][dim][dim]
    const float *key;            // [layers][kv_heads * head size][dim]
    const float *value;          // [layers][kv_heads * head size][dim]
    const float *attention_out;  // [layers][dim][dim]
    const float *hidden_norm;    // [layers][dim]
    const float *gate;           // [layers][hidden][dim]
    const float *down;           // [layers][dim][hidden]
    const float *up;             // [layers][hidden][dim]
    const float *final_norm;     // [dim]
    const float *output;         // [vocab][dim]; the embedding when the file has no separate one

    void *map;
    size_t map_size;
};

// Returns NULL, or what is wrong with the file. Close the model only after success.
const char *model_open(struct model *m, const char *path);
void model_close(struct model *m);

#endif
