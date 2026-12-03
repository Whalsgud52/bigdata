#!/usr/bin/env python3
"""
Streaming Algorithms Assignment
Student: 2343538 Cho Min-hyeong (조민형)

Algorithms:
  1) Bloom Filter: membership test for (UserID, MovieID) pairs
  2) Count-Min Sketch: approximate rating frequency per MovieID

The input is MovieLens 1M ratings.dat, one record per line:
UserID::MovieID::Rating::Timestamp

Run:
  python streaming_algorithms.py --ratings data/ml-1m/ratings.dat --output outputs
Only the algorithm passes are streaming. A separate exact set/Counter pass is
used as Ground Truth for evaluation and is excluded from algorithm memory.
"""
import argparse
import csv
import math
import random
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

MASK64 = (1 << 64) - 1
SEED = 20261203

def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)

def parse_line(line):
    user_id, movie_id, rating, timestamp = line.strip().split("::")
    return int(user_id), int(movie_id), int(rating), int(timestamp)

def read_stream(path):
    # Read one record at a time; the full ratings file is never loaded here.
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            if line.strip():
                yield parse_line(line)

class BloomFilter:
    def __init__(self, expected_items, bits_per_item):
        self.expected_items = expected_items
        self.m = math.ceil(expected_items * bits_per_item)
        self.k = max(1, round(bits_per_item * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)

    def positions(self, user_id, movie_id):
        key = ((user_id & 0xffffffff) << 32) | (movie_id & 0xffffffff)
        h1 = mix64(key ^ 0x243F6A8885A308D3)
        h2 = mix64(key ^ 0x13198A2E03707344) | 1
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, user_id, movie_id):
        for pos in self.positions(user_id, movie_id):
            self.bits[pos >> 3] |= (1 << (pos & 7))

    def contains(self, user_id, movie_id):
        for pos in self.positions(user_id, movie_id):
            if not (self.bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def memory_bytes(self):
        return sys.getsizeof(self.bits)

class CountMinSketch:
    def __init__(self, width, depth):
        self.width, self.depth = width, depth
        self.table = array("Q", [0]) * (width * depth)
        self.seeds = [0x9E3779B97F4A7C15 * (i + 1) & MASK64
                      for i in range(depth)]

    def update(self, item, count=1):
        x = int(item) & MASK64
        for row, seed in enumerate(self.seeds):
            idx = mix64(x ^ seed) % self.width
            self.table[row * self.width + idx] += count

    def estimate(self, item):
        x = int(item) & MASK64
        return min(
            self.table[row * self.width + (mix64(x ^ seed) % self.width)]
            for row, seed in enumerate(self.seeds)
        )

    def memory_bytes(self):
        return (sys.getsizeof(self.table) + sys.getsizeof(self.seeds)
                + sum(sys.getsizeof(x) for x in self.seeds))

def build_ground_truth(ratings_path):
    exact_pairs = set()
    exact_counts = Counter()
    users, movies = set(), set()
    total = 0
    for uid, mid, rating, ts in read_stream(ratings_path):
        total += 1
        exact_pairs.add((uid, mid))
        exact_counts[mid] += 1
        users.add(uid); movies.add(mid)
    return total, exact_pairs, exact_counts, users, movies

def make_queries(exact_pairs, max_user, max_movie, n=100_000):
    rng = random.Random(SEED)
    absent = set()
    while len(absent) < n:
        pair = (rng.randint(1, max_user), rng.randint(1, max_movie))
        if pair not in exact_pairs:
            absent.add(pair)
    positives = list(exact_pairs)[:n]
    return list(absent), positives

def run(ratings_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    total, exact_pairs, exact_counts, users, movies = build_ground_truth(ratings_path)
    unique_pairs = len(exact_pairs)
    absent, positives = make_queries(exact_pairs, max(users), max(movies))
    bloom_results, cms_results = [], []

    for bpi in [6, 8, 10, 12]:
        bf = BloomFilter(unique_pairs, bpi)
        start = time.perf_counter()
        for uid, mid, rating, ts in read_stream(ratings_path):
            bf.add(uid, mid)
        elapsed = time.perf_counter() - start
        start_q = time.perf_counter()
        fp = sum(bf.contains(uid, mid) for uid, mid in absent)
        query_seconds = time.perf_counter() - start_q
        fn = sum(not bf.contains(uid, mid) for uid, mid in positives)
        bloom_results.append({
            "bits_per_item": bpi, "bit_array_bits": bf.m, "hash_functions": bf.k,
            "memory_bytes": bf.memory_bytes(), "build_seconds": elapsed,
            "throughput_records_sec": total / elapsed,
            "query_seconds_100k": query_seconds,
            "false_positives": fp, "queries": len(absent),
            "observed_fpr": fp / len(absent),
            "theoretical_fpr": (1 - math.exp(-bf.k * unique_pairs / bf.m)) ** bf.k,
            "false_negatives": fn
        })

    for width, depth in [(256,3), (512,4), (1024,4), (2048,5), (4096,5)]:
        cms = CountMinSketch(width, depth)
        start = time.perf_counter()
        for uid, mid, rating, ts in read_stream(ratings_path):
            cms.update(mid)
        elapsed = time.perf_counter() - start
        errors = [cms.estimate(mid) - exact_counts[mid] for mid in exact_counts]
        abs_errors = [abs(e) for e in errors]
        mae = sum(abs_errors) / len(abs_errors)
        rmse = math.sqrt(sum(e*e for e in errors) / len(errors))
        cms_results.append({
            "width": width, "depth": depth, "counters": width*depth,
            "memory_bytes": cms.memory_bytes(), "build_seconds": elapsed,
            "throughput_records_sec": total / elapsed,
            "mae": mae, "rmse": rmse, "max_overestimate": max(errors),
            "total_abs_error": sum(abs_errors),
            "relative_total_error_pct": sum(abs_errors) / total * 100,
            "underestimation_count": sum(e < 0 for e in errors),
            "overestimation_count": sum(e > 0 for e in errors),
            "exact_count": sum(e == 0 for e in errors)
        })

    for rows, filename in [(bloom_results, "bloom_results.csv"),
                           (cms_results, "count_min_sketch_results.csv")]:
        with open(output_dir / filename, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)

    print(f"Records: {total:,}; unique pairs: {unique_pairs:,}; "
          f"users: {len(users):,}; movies: {len(movies):,}")
    print("Bloom Filter results:")
    for r in bloom_results:
        print(r)
    print("Count-Min Sketch results:")
    for r in cms_results:
        print(r)
    print("CSV results saved to:", output_dir.resolve())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", required=True, help="Path to MovieLens ratings.dat")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()
    run(Path(args.ratings), Path(args.output))
