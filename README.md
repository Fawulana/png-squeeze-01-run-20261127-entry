# png-squeeze — squeeze screenshots into the smallest PNG

One program, `main.ts` (Node 22, stdlib only, no dependencies, no network),
that reads each 1280x720 RGBA screenshot in `/input/<id>/image.png` and writes
it back losslessly as a PNG in `/output/<id>/image.png`, in as few bytes as
possible. One run answers all 8 instances; two runs write identical bytes.

## How it works

1. **Decode** — our own PNG decoder (inflate + unfilter) to RGBA.
2. **Analyse** — opaque? grey? distinct colours (<= 256)? one transparent key?
3. **Lossless forms** — every form that can hold the image exactly:
   - palette (colour type 3) when <= 256 colours, in four entry orders (by
     count, by luminance, by first occurrence, greedy nearest-neighbour in RGB
     space), transparent entries first so `tRNS` stays short;
   - grey (type 0) / grey+alpha (type 4) when every pixel is grey;
   - RGB (type 2) with a `tRNS` key when opaque or a single transparent value;
   - RGBA (type 6) otherwise.
4. **Filter screen** — per row, fixed filters 0-4, minimum signed-sum, fewest
   distinct byte pairs, and per-row brute force (each filter weighed by a real
   deflate of the row after the 32 KiB written before it). Candidates are
   weighed by zlib level 6; the smallest wins.
5. **Compress three ways, keep the smallest**:
   - zlib level 9 under several strategies (single shot);
   - zlib level 9 in 256 KiB blocks (sync-flush boundaries), so each block
     gets its own Huffman table;
   - our own **optimal-parsing DEFLATE**: hash-chain LZ77 (4-byte hash) +
     dynamic-programming optimal parse (fixed-Huffman cost model, then
     re-parsed with dynamic Huffman lengths), package-merge length-limited
     Huffman, 256 KiB blocks. It wins measurably on filtered
     (adaptive-filter) images and loses on unfiltered ones, so it runs only
     for the largest such images (at most three, bounded work) and is used
     only when actually smaller.
6. **Write** — only IHDR, PLTE, tRNS, IDAT, IEND; bit depth 8, no interlace.

## Determinism and budget

No clock reads, no environment reads as a source of variation, no randomness:
the work per image is fixed, so two executions write identical bytes. Runtime
on the practice set is ~39 s on one CPU, inside the 60 s wall.

## Practice-set results (kit scorer, 8/8 answered, passed)

| instance | theme | bytes | points (x1000) |
|----------|-------|------:|---------------:|
| i001 | flat  | 12,326 | 726,736 |
| i002 | rich  | 51,345 | 711,677 |
| i003 | alpha | 101,946 | 703,407 |
| i004 | grey  | 101,296 | 722,310 |
| i005 | flat  | 16,355 | 749,286 |
| i006 | rich  | 173,760 | 708,167 |
| i007 | alpha | 60,625 | 704,619 |
| i008 | grey  | 24,527 | 723,359 |
| **total** | | **542,180** | **score 718,695** |

For comparison on the same set: house baseline fixed-paeth 704,151 bytes
(~420,000 points); the kit's scale compressor 582,079 bytes (666,670 points);
a zopfli reference measured 493,801 bytes (~768,000 points).

## Files

- `main.ts` — the whole program (decoder, forms, filters, three compressors).
- `LICENSE` — MIT.
