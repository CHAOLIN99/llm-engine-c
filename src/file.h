#ifndef FILE_H
#define FILE_H

#include <stddef.h>

struct file {
    void *bytes;
    size_t size;
};

// Maps a file read-only. Returns NULL, or what is wrong with it. Close only after success.
const char *file_open(struct file *f, const char *path, size_t smallest);
void file_close(const struct file *f);

#endif
