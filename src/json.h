// Minimal JSON reader for manifest.json. Parses the whole text into a tree; read-only.
#ifndef QW_JSON_H
#define QW_JSON_H

#include <stdint.h>

typedef enum { JSON_NULL, JSON_BOOL, JSON_NUM, JSON_STR, JSON_ARR, JSON_OBJ } json_kind;

typedef struct json {
    json_kind kind;
    double num;
    int64_t inum;          // exact integer value when the number has no fraction
    char *str;             // JSON_STR value, or the key when this node is an object member
    struct json *child;    // first element / member
    struct json *next;     // next sibling
    char *key;
} json;

json *json_parse(const char *text, char *err, int errlen);   // NULL on error
void  json_free(json *j);
json *json_get(const json *obj, const char *key);              // NULL if missing
json *json_at(const json *arr, int i);
int   json_len(const json *arr);
int64_t json_int(const json *j, int64_t dflt);
double  json_num(const json *j, double dflt);
const char *json_str(const json *j, const char *dflt);

#endif
