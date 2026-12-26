#include "file.h"

#include <fcntl.h>
#include <stdbool.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

const char *file_open(struct file *f, const char *path, size_t smallest) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return "cannot open the file";
    }
    struct stat info;
    const bool sized = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= (off_t)smallest;
    f->bytes = sized ? mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (!sized) {
        return "a folder, or too short to be the right file";
    }
    if (f->bytes == MAP_FAILED) {
        return "cannot map the file into memory";
    }
    f->size = (size_t)info.st_size;
    return NULL;
}

void file_close(const struct file *f) {
    munmap(f->bytes, f->size);
}
