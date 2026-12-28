#ifndef MODEL_H
#define MODEL_H

#include "file.h"
#include "kernels.h"

// Weights point into the memory-mapped file. Per-layer weights hold all layers back to back.
struct model {
    int bits; // of each weight in a matrix: 32, 8 or 4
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

// Reads two kinds of file. The llama2.c kind: 7 int32, then 32-bit floats. Ours, written by
// tools/convert.c: MODEL_HEADER int32, the three norms as floats, then the matrices in the order above,
// each as its scales and then its rows, stored as src/kernels.h describes. In ours, every part starts at a
// multiple of 64 bytes, and the header holds MODEL_MAGIC, version 1, the bits, the 7 numbers above in this
// order: dim, hidden, layers, heads, kv_heads, vocab, context; then 1 if there is a separate output matrix,
// and zeros.
enum { MODEL_MAGIC = 0x434d4c4c, MODEL_HEADER = 16 }; // "LLMC" in the file
enum { MODEL_LONGEST_ROW = 1 << 17 }; // of our kind, so that a sum of products of bytes fits in 32 bits

// Returns NULL, or what is wrong with the file. Close the model only after success.
const char *model_open(struct model *m, const char *path);
void model_close(struct model *m);

#endif
