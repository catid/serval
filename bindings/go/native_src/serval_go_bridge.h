#ifndef SERVAL_GO_BRIDGE_H
#define SERVAL_GO_BRIDGE_H

#include "serval/serval.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void* serval_go_aligned_alloc(size_t alignment, size_t size);
void  serval_go_aligned_free(void* ptr);

#ifdef __cplusplus
}
#endif

#endif /* SERVAL_GO_BRIDGE_H */
