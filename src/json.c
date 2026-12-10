#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"

#define JSON_MAX_DEPTH 64   // the manifest nests 4 deep; deeper input is refused instead of exhausting the stack

typedef struct { const char *p; char *err; int errlen; int depth; } P;

static void fail(P *p, const char *msg) {
    if (p->err && !p->err[0]) snprintf(p->err, p->errlen, "%s near '%.20s'", msg, p->p);
}

static void ws(P *p) { while (*p->p && isspace((unsigned char) *p->p)) p->p++; }

static json *node(json_kind k) { json *j = calloc(1, sizeof *j); j->kind = k; return j; }

// 4 hex digits at s into *v; 0 if any is missing (never reads past a NUL)
static int hex4(const char *s, unsigned *v) {
    *v = 0;
    for (int i = 0; i < 4; i++) {
        const int c = (unsigned char) s[i];
        if (!isxdigit(c)) return 0;
        *v = *v * 16 + (unsigned) (isdigit(c) ? c - '0' : tolower(c) - 'a' + 10);
    }
    return 1;
}

static char *parse_string(P *p) {
    if (*p->p != '"') { fail(p, "expected string"); return NULL; }
    p->p++;
    size_t cap = 32, n = 0;
    char *s = malloc(cap);
    while (*p->p && *p->p != '"') {
        unsigned c = (unsigned char) *p->p++;
        if (c == '\\') {
            if (!*p->p) break;   // a backslash at the very end: unterminated
            char e = *p->p++;
            switch (e) {
                case 'n': c = '\n'; break; case 't': c = '\t'; break; case 'r': c = '\r'; break;
                case 'b': c = '\b'; break; case 'f': c = '\f'; break;
                case 'u': {
                    unsigned v, lo;
                    if (!hex4(p->p, &v)) { fail(p, "bad \\u escape"); free(s); return NULL; }
                    p->p += 4;
                    // a surrogate pair; a lone surrogate is kept as is
                    if (v >= 0xD800 && v < 0xDC00 && p->p[0] == '\\' && p->p[1] == 'u' && hex4(p->p + 2, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                        p->p += 6;
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    char buf[4]; int k = 0;
                    if (v < 0x80) buf[k++] = (char) v;
                    else if (v < 0x800) { buf[k++] = (char) (0xC0 | (v >> 6)); buf[k++] = (char) (0x80 | (v & 63)); }
                    else if (v < 0x10000) { buf[k++] = (char) (0xE0 | (v >> 12)); buf[k++] = (char) (0x80 | ((v >> 6) & 63)); buf[k++] = (char) (0x80 | (v & 63)); }
                    else { buf[k++] = (char) (0xF0 | (v >> 18)); buf[k++] = (char) (0x80 | ((v >> 12) & 63)); buf[k++] = (char) (0x80 | ((v >> 6) & 63)); buf[k++] = (char) (0x80 | (v & 63)); }
                    for (int i = 0; i < k; i++) { if (n + 1 >= cap) s = realloc(s, cap *= 2); s[n++] = buf[i]; }
                    continue;
                }
                default: c = (unsigned char) e;
            }
        }
        if (n + 1 >= cap) s = realloc(s, cap *= 2);
        s[n++] = (char) c;
    }
    if (*p->p != '"') { fail(p, "unterminated string"); free(s); return NULL; }
    p->p++;
    s[n] = 0;
    return s;
}

static json *parse_value(P *p);

// an object or array; p->p is at its opening bracket
static json *parse_container(P *p, int obj) {
    json *j = node(obj ? JSON_OBJ : JSON_ARR), **tail = &j->child;
    p->p++;
    ws(p);
    if (*p->p == (obj ? '}' : ']')) { p->p++; return j; }
    for (;;) {
        char *key = NULL;
        if (obj) {
            ws(p);
            key = parse_string(p);
            if (!key) { json_free(j); return NULL; }
            ws(p);
            if (*p->p != ':') { fail(p, "expected ':'"); free(key); json_free(j); return NULL; }
            p->p++;
        }
        json *v = parse_value(p);
        if (!v) { free(key); json_free(j); return NULL; }
        v->key = key;
        *tail = v; tail = &v->next;
        ws(p);
        if (*p->p == ',') { p->p++; continue; }
        if (*p->p == (obj ? '}' : ']')) { p->p++; return j; }
        fail(p, "expected ',' or closing bracket");
        json_free(j);
        return NULL;
    }
}

static json *parse_value(P *p) {
    ws(p);
    char c = *p->p;
    if (c == '{' || c == '[') {
        if (p->depth >= JSON_MAX_DEPTH) { fail(p, "nested too deeply"); return NULL; }
        p->depth++;
        json *j = parse_container(p, c == '{');
        p->depth--;
        return j;
    }
    if (c == '"') { char *s = parse_string(p); if (!s) return NULL; json *j = node(JSON_STR); j->str = s; return j; }
    if (!strncmp(p->p, "true", 4)) { p->p += 4; json *j = node(JSON_BOOL); j->num = 1; j->inum = 1; return j; }
    if (!strncmp(p->p, "false", 5)) { p->p += 5; return node(JSON_BOOL); }
    if (!strncmp(p->p, "null", 4)) { p->p += 4; return node(JSON_NULL); }
    if (c == '-' || isdigit((unsigned char) c)) {
        json *j = node(JSON_NUM);
        const char *start = p->p;
        char *end;
        j->num = strtod(start, &end);
        // integers are read exactly: offsets and hash constants exceed double precision
        int is_int = 1;
        for (const char *q = start; q < end; q++) if (*q == '.' || *q == 'e' || *q == 'E') is_int = 0;
        j->inum = is_int ? (int64_t) strtoull(start + (*start == '-'), NULL, 10) * (*start == '-' ? -1 : 1) : (int64_t) j->num;
        p->p = end;
        return j;
    }
    fail(p, "unexpected character");
    return NULL;
}

json *json_parse(const char *text, char *err, int errlen) {
    P p = { text, err, errlen, 0 };
    if (err && errlen) err[0] = 0;
    json *j = parse_value(&p);
    return j;
}

void json_free(json *j) {
    while (j) {
        json *n = j->next;
        json_free(j->child);
        free(j->str);
        free(j->key);
        free(j);
        j = n;
    }
}

json *json_get(const json *o, const char *key) {
    if (!o || o->kind != JSON_OBJ) return NULL;
    for (json *c = o->child; c; c = c->next) if (c->key && !strcmp(c->key, key)) return c;
    return NULL;
}

json *json_at(const json *a, int i) {
    if (!a) return NULL;
    json *c = a->child;
    while (c && i--) c = c->next;
    return c;
}

int json_len(const json *a) {
    int n = 0;
    if (a) for (json *c = a->child; c; c = c->next) n++;
    return n;
}

int64_t json_int(const json *j, int64_t d) { return j && (j->kind == JSON_NUM || j->kind == JSON_BOOL) ? j->inum : d; }
double json_num(const json *j, double d) { return j && (j->kind == JSON_NUM || j->kind == JSON_BOOL) ? j->num : d; }
const char *json_str(const json *j, const char *d) { return j && j->kind == JSON_STR ? j->str : d; }
