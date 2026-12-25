// Continuum fork: the residency counts (ggml-metal-residency-counts.h) under a clock the test owns. No Metal, no device:
// the counts are compiled into this test, so it runs on every machine.
//
// regression for Codex's review of sage#216 (9864c4ee4): one mark for "the newest unreturned request" was overwritten by
// a second request and cleared when that one returned, so a first request still inside the kernel read as age 0.
// what this catches: a stuck request hidden by a later one that returned, in either order or begun at the same instant,
// and a keep-alive count that drifts when a removal takes several entries or none.
#include "../ggml/src/ggml-metal/ggml-metal-residency-counts.h"

#include <cstdio>
#include <cstdlib>

static int failed = 0;

static void expect(const char * what, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %llu, want %llu\n", what, (unsigned long long) got, (unsigned long long) want);
        failed += 1;
    }
}

int main(void) {
    const ggml_metal_residency_counts start = ggml_metal_residency_counts_read(0);
    expect("nothing in flight at start", start.in_flight, 0);
    expect("no age at start", start.in_flight_ns, 0);

    // A at 10, B at 20, B returns at 30, read at 40: A is still inside and has been for 30
    ggml_metal_residency_request a, b;
    ggml_metal_residency_counts_began(&a, 10);
    ggml_metal_residency_counts_began(&b, 20);
    ggml_metal_residency_counts read = ggml_metal_residency_counts_read(25);
    expect("two inside", read.in_flight, 2);
    expect("the oldest's age while both are inside", read.in_flight_ns, 15);
    ggml_metal_residency_counts_returned(&b, 30, 7);
    read = ggml_metal_residency_counts_read(40);
    expect("the newer returned: one inside", read.in_flight, 1);
    expect("the newer returned: the older's age", read.in_flight_ns, 30);
    expect("the newer returned: one request counted", read.requests - start.requests, 1);
    expect("the newer returned: its bytes", read.request_bytes - start.request_bytes, 7);
    expect("the newer returned: its time", read.request_ns - start.request_ns, 10);
    ggml_metal_residency_counts_returned(&a, 50, 5);
    read = ggml_metal_residency_counts_read(60);
    expect("both returned: none inside", read.in_flight, 0);
    expect("both returned: no age", read.in_flight_ns, 0);
    expect("both returned: two requests", read.requests - start.requests, 2);
    expect("both returned: the time of both", read.request_ns - start.request_ns, 50);
    expect("both returned: the longest", read.request_ns_max, 40);

    // the other order: the older returns first, the newer is still inside
    ggml_metal_residency_counts_began(&a, 100);
    ggml_metal_residency_counts_began(&b, 120);
    ggml_metal_residency_counts_returned(&a, 130, 0);
    read = ggml_metal_residency_counts_read(150);
    expect("the older returned: one inside", read.in_flight, 1);
    expect("the older returned: the newer's age", read.in_flight_ns, 30);
    ggml_metal_residency_counts_returned(&b, 160, 0);
    expect("then none inside", ggml_metal_residency_counts_read(170).in_flight, 0);

    // begun at the same instant: two requests, and one returning leaves the other
    ggml_metal_residency_counts_began(&a, 200);
    ggml_metal_residency_counts_began(&b, 200);
    ggml_metal_residency_counts_returned(&a, 210, 0);
    read = ggml_metal_residency_counts_read(230);
    expect("equal starts: one inside", read.in_flight, 1);
    expect("equal starts: its age", read.in_flight_ns, 30);
    ggml_metal_residency_counts_returned(&b, 240, 0);

    // linked newer-first (each caller reads the clock before it links): the age is still the oldest's
    ggml_metal_residency_counts_began(&a, 320);
    ggml_metal_residency_counts_began(&b, 300);
    expect("linked out of time's order: the oldest's age", ggml_metal_residency_counts_read(350).in_flight_ns, 50);
    // a clock read before a request's start never wraps into an age
    expect("a read before the start is no age", ggml_metal_residency_counts_read(290).in_flight_ns, 0);
    ggml_metal_residency_counts_returned(&a, 360, 0);
    ggml_metal_residency_counts_returned(&b, 360, 0);
    expect("all returned", ggml_metal_residency_counts_read(400).in_flight, 0);

    // the keep-alive's list, by its own count: one set added twice, one removal that takes both, one that takes none
    const uint64_t listed = ggml_metal_residency_counts_read(0).registered;
    ggml_metal_residency_counts_registered(0, 1);
    ggml_metal_residency_counts_registered(1, 2);
    expect("two entries", ggml_metal_residency_counts_read(0).registered - listed, 2);
    ggml_metal_residency_counts_registered(2, 0);
    expect("a removal that took both", ggml_metal_residency_counts_read(0).registered, listed);
    ggml_metal_residency_counts_registered(0, 0);
    expect("a removal that took none", ggml_metal_residency_counts_read(0).registered, listed);

    if (failed != 0) {
        return EXIT_FAILURE;
    }
    printf("residency counts: ok\n");
    return EXIT_SUCCESS;
}
