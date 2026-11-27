#include "hash/sha256/sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void fill(unsigned char * data, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        data[i] = (unsigned char) (i * 31 + 7);
    }
}

static int check(const unsigned char * digest, const char * expected, size_t size, const char * mode, size_t boundary) {
    static const char hex[] = "0123456789abcdef";
    char actual[2 * SHA256_DIGEST_SIZE + 1] = { 0 };
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        actual[2 * i]     = hex[digest[i] >> 4];
        actual[2 * i + 1] = hex[digest[i] & 15];
    }
    if (strcmp(actual, expected) == 0) {
        return 0;
    }
    fprintf(stderr, "SHA-256 size=%zu %s=%zu: expected %s, got %s\n", size, mode, boundary, expected, actual);
    return 1;
}

static int test(void) {
    // Reference digests from Python hashlib.sha256.
    static const struct {
        size_t size;
        const char * expected;
    } cases[] = {
        {    0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        {    1, "ca358758f6d27e6cf45272937977a748fd88391db679ceda7dc7bf1f005ee879" },
        {   55, "8aa994584139d128848eeebc4e815639ba5ab6e6e39574195a63ac4f14f7c43b" },
        {   56, "ad574708f75c044c9b85de64cb568ee7711ff4f36448c6242f053ba8f6cc2b63" },
        {   63, "280ed3e8ff1df845b2e7dfe6ac6cee817bef20e783cc65abc41b818b4d2fe076" },
        {   64, "c6ab9724ade5b6a7a1edfffb12f3aa9181351355af8fd08c919952ad211339dd" },
        {   65, "788367c73c7ddf4c53f65e68cc0d943e6227ab55b0e78ba63ace822b1c6301c0" },
        {  119, "3d610547d68216dedf7435a4fb6260353911f6b3fd3f18805ddb8be285d726fe" },
        {  120, "1f80156a804cb7862ad113e8200e9d74499723e7c7854d5f48776d3148e09656" },
        {  128, "cc548ca2dec1f6fe4f58b2e27aa9c7521607df1130d140b55a4dad0665302356" },
        {  288, "2cc3c5be46fcccd4e9d0b5b5d8c69914b58f014dd126242665e41460a3486554" },
        { 4097, "bb37fb3430fb3bc003f70512ee0189aec84b029b221885c8f16280d1b935483e" },
    };
    unsigned char storage[4098];
    unsigned char * data = storage + 1;
    fill(data, sizeof(storage) - 1);

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const size_t size = cases[i].size;
        unsigned char digest[SHA256_DIGEST_SIZE];
        sha256_hash(digest, data, size);
        if (check(digest, cases[i].expected, size, "one-shot", size)) {
            return 1;
        }
        for (size_t split = 0; split <= size && split <= 129; ++split) {
            sha256_t hash;
            sha256_init(&hash);
            sha256_update(&hash, data, split);
            sha256_update(&hash, NULL, 0);
            sha256_update(&hash, data + split, size - split);
            sha256_final(&hash, digest);
            if (check(digest, cases[i].expected, size, "split", split)) {
                return 1;
            }
        }
        sha256_t hash;
        sha256_init(&hash);
        for (size_t offset = 0; offset < size;) {
            const size_t remaining = size - offset;
            const size_t chunk = remaining < 61 ? remaining : 61;
            sha256_update(&hash, data + offset, chunk);
            offset += chunk;
        }
        sha256_final(&hash, digest);
        if (check(digest, cases[i].expected, size, "chunk", 61)) {
            return 1;
        }
    }
    return 0;
}

static int benchmark(void) {
    static const struct {
        const char * name;
        size_t size;
        size_t iterations;
        size_t chunk;
    } cases[] = {
        { "single_block",    64,             300000, 0    },
        { "prompt_prefix",   288,            160000, 0    },
        { "media_one_shot",  4 * 1024 * 1024,     16, 0    },
        { "media_streamed", 4 * 1024 * 1024,     16, 4093 },
    };
    const size_t max_size = 4 * 1024 * 1024;
    unsigned char * data = malloc(max_size);
    if (!data) {
        return 1;
    }
    fill(data, max_size);
    puts("workload,bytes,iterations,cpu_seconds,digest_sum");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const size_t size = cases[i].size;
        const size_t chunk = cases[i].chunk;
        unsigned long digest_sum = 0;
        const clock_t start = clock();
        for (size_t j = 0; j < cases[i].iterations; ++j) {
            unsigned char digest[SHA256_DIGEST_SIZE];
            if (chunk == 0) {
                sha256_hash(digest, data, size);
            } else {
                sha256_t hash;
                sha256_init(&hash);
                for (size_t offset = 0; offset < size; offset += chunk) {
                    const size_t remaining = size - offset;
                    sha256_update(&hash, data + offset, remaining < chunk ? remaining : chunk);
                }
                sha256_final(&hash, digest);
            }
            digest_sum += digest[j % sizeof(digest)];
        }
        const clock_t end = clock();
        if (start == (clock_t) -1 || end == (clock_t) -1 || end <= start) {
            free(data);
            return 1;
        }
        printf("%s,%zu,%zu,%.6f,%lu\n", cases[i].name, size, cases[i].iterations,
                (double) (end - start) / CLOCKS_PER_SEC, digest_sum);
    }
    free(data);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 1) {
        return test();
    }
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        return benchmark();
    }
    fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
    return 1;
}
