/*
Copyright 2026 The Aibrix Team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package cache

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/aibrix/pkg/metrics"
	"github.com/vllm-project/aibrix/pkg/utils"
)

// BenchmarkPodMetricsScrapeBound compares bounds on what a pod's ScrapeCache keeps; it is for that
// comparison and no part of the pull request. Each payload is the vLLM sample with every line that
// carries engine="0" written once for each engine, as a data-parallel vLLM server writes its series;
// with one engine it is the sample. For each payload:
//   - mode=closed and mode=<bound>, pattern=unchanged and pattern=request_end: one pod scraped
//     through the worker as in BenchmarkPodMetricsScrapeChanging, against a server that alternates
//     between the payload and a second body, which equals the payload (unchanged) or differs from
//     it in the request_end families. With mode=closed the pod's cache is closed before its first
//     scrape, so that every scrape is parsed without a cache; otherwise the bound is set to the
//     mode's value. "kept" is 1 if the cache keeps a scrape after the timed scrapes, and the
//     benchmark requires that this is what the read bytes and the bound say.
//   - mode=<bound>, pattern=heap: the heap that the kept scrape of one pod holds, measured as
//     BenchmarkScrapeCacheMemory measures it, through the fetcher with the families the worker
//     asks for.
//
// "read-B" is the payload's read bytes, which the bound is set against: the bytes of the lines of
// the families the worker reads, counted as BenchmarkPodMetricsScrapeChanging counts them. On the
// vLLM sample that is the filter's count, since each read family starts with a HELP or TYPE line.
func BenchmarkPodMetricsScrapeBound(b *testing.B) {
	sample, err := os.ReadFile("../metrics/testdata/vllm_metrics.txt")
	require.NoError(b, err)
	require.True(b, bytes.HasSuffix(sample, []byte("\n")),
		"the vLLM sample must end with a newline: the payloads are built from whole lines")
	c := &Store{engineMetricsFetcher: metrics.NewEngineMetricsFetcher()}
	requested := c.getAllAvailableMetrics()
	read := map[string]bool{}
	for _, name := range requested {
		if def, ok := metrics.Metrics[name]; ok && def.MetricSource == metrics.PodRawMetrics {
			if raw, ok := def.EngineMetricsNameMapping["vllm"]; ok {
				read[raw] = true
			}
		}
	}
	readBytes := func(text []byte) int {
		total := 0
		forEachSampleLine(text, func(family string, line []byte) []byte {
			if read[family] {
				total += len(line)
			}
			return line
		})
		return total
	}
	// The families of the pattern request_end of BenchmarkPodMetricsScrapeChanging.
	requestEnd := map[string]bool{}
	for _, family := range []string{"http_request_duration_highr_seconds", "http_request_duration_seconds",
		"vllm:e2e_request_latency_seconds", "vllm:kv_cache_usage_perc", "vllm:num_requests_running",
		"vllm:request_decode_time_seconds", "vllm:request_generation_tokens", "vllm:request_inference_time_seconds",
		"vllm:request_prefill_time_seconds", "vllm:request_prompt_tokens", "vllm:request_queue_time_seconds",
		"vllm:request_time_per_output_token_seconds",
		"vllm:generation_tokens_total", "vllm:inter_token_latency_seconds", "vllm:iteration_tokens_total"} {
		requestEnd[family] = true
	}
	type mode struct {
		name  string
		bound int // 0: the cache closed
	}
	modes := []mode{{"closed", 0}, {"64KiB", 64 << 10}, {"128KiB", 128 << 10}, {"256KiB", 256 << 10}}
	// serve returns the port of a server that alternates between two bodies, closed when the
	// sub-benchmark b's run ends.
	serve := func(b *testing.B, first, second []byte) string {
		bodies := [2][]byte{first, second}
		var requests atomic.Int64
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write(bodies[requests.Add(1)%2])
		}))
		b.Cleanup(server.Close)
		_, port, err := net.SplitHostPort(server.Listener.Addr().String())
		require.NoError(b, err)
		return port
	}

	for _, engines := range []int{1, 2, 4, 8} {
		var payload []byte
		for _, line := range bytes.SplitAfter(sample, []byte("\n")) {
			if !bytes.Contains(line, []byte(`engine="0"`)) {
				payload = append(payload, line...)
				continue
			}
			for i := 0; i < engines; i++ {
				payload = append(payload, bytes.Replace(line, []byte(`engine="0"`), []byte(fmt.Sprintf(`engine="%d"`, i)), 1)...)
			}
		}
		if engines == 1 {
			require.Equal(b, sample, payload)
		}
		// As in BenchmarkPodMetricsScrapeChanging: every value of a changed family grows by 1.
		requestEndBody := forEachSampleLine(bytes.Clone(payload), func(family string, line []byte) []byte {
			if !requestEnd[family] || line[0] == '#' {
				return line
			}
			space := bytes.LastIndexByte(line, ' ')
			value, err := strconv.ParseFloat(strings.TrimSpace(string(line[space+1:])), 64)
			require.NoError(b, err, "%s", line)
			return append(append(line[:space+1:space+1], strconv.FormatFloat(value+1, 'g', -1, 64)...), '\n')
		})
		// As there too: the two bodies differ in the chosen families and in nothing else.
		lines := func(text []byte) map[string]string {
			byFamily := map[string]string{}
			forEachSampleLine(text, func(family string, line []byte) []byte {
				byFamily[family] += string(line)
				return line
			})
			return byFamily
		}
		before, after := lines(payload), lines(requestEndBody)
		require.Equal(b, len(before), len(after))
		for family, text := range before {
			require.Equal(b, requestEnd[family], text != after[family], "%s", family)
		}

		for _, m := range modes {
			for _, pattern := range []struct {
				name   string
				second []byte
			}{{"unchanged", payload}, {"request_end", requestEndBody}} {
				kept := m.bound > 0 && readBytes(payload) <= m.bound
				require.Equal(b, kept, m.bound > 0 && readBytes(pattern.second) <= m.bound,
					"engines=%d %s %s: both bodies on one side of the bound", engines, m.name, pattern.name)
				b.Run(fmt.Sprintf("engines=%d/mode=%s/pattern=%s", engines, m.name, pattern.name), func(b *testing.B) {
					port := serve(b, payload, pattern.second)
					// Both bodies parse and convert with the same errors.
					endpoint := net.JoinHostPort("127.0.0.1", port)
					first, err := c.engineMetricsFetcher.FetchAllTypedMetrics(context.Background(), endpoint, "vllm", "bench", requested)
					require.NoError(b, err)
					next, err := c.engineMetricsFetcher.FetchAllTypedMetrics(context.Background(), endpoint, "vllm", "bench", requested)
					require.NoError(b, err)
					require.Equal(b, len(first.Errors), len(next.Errors))
					require.Equal(b, len(first.ModelMetrics), len(next.ModelMetrics))

					pod := newReadyMetricsPod("bench", "uid-bench")
					pod.Status.PodIP = "127.0.0.1"
					pod.Labels[MetricPortLabel] = port
					c.metaPods.Store(utils.GeneratePodKey(pod.Namespace, pod.Name), pod)
					if m.bound == 0 {
						pod.scrapeCache.Close()
					} else {
						previous := metrics.SetMaxKeptScrapeLines(m.bound)
						defer metrics.SetMaxKeptScrapeLines(previous)
					}
					scrape := func() {
						jobs := make(chan podMetricsJob, 1)
						jobs <- podMetricsJob{Pod: pod}
						close(jobs)
						c.worker(jobs)
					}

					b.ReportAllocs()
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						scrape()
					}
					b.StopTimer()
					require.Equal(b, kept, pod.scrapeCache.HasKeptScrape(), "kept after the timed scrapes")
					b.ReportMetric(float64(btoi(kept)), "kept")
					b.ReportMetric(float64(readBytes(payload)), "read-B")
				})
			}
		}

		for _, m := range modes[1:] {
			kept := readBytes(payload) <= m.bound
			b.Run(fmt.Sprintf("engines=%d/mode=%s/pattern=heap", engines, m.name), func(b *testing.B) {
				const pods = 100
				endpoint := net.JoinHostPort("127.0.0.1", serve(b, payload, payload))
				previous := metrics.SetMaxKeptScrapeLines(m.bound)
				defer metrics.SetMaxKeptScrapeLines(previous)
				heap := func() (alloc, inuse int64) {
					runtime.GC()
					var ms runtime.MemStats
					runtime.ReadMemStats(&ms)
					return int64(ms.HeapAlloc), int64(ms.HeapInuse)
				}
				scrapeAll := func(caches []metrics.ScrapeCache) {
					for i := 0; i < pods; i++ {
						var cache *metrics.ScrapeCache
						if caches != nil {
							cache = &caches[i]
						}
						_, err := c.engineMetricsFetcher.FetchAllTypedMetricsWithCache(context.Background(), endpoint, "vllm", "bench", requested, cache)
						require.NoError(b, err)
					}
				}

				// As BenchmarkScrapeCacheMemory: the heap after a collection with the kept scrapes,
				// less the same reading after as many scrapes without them, per pod.
				var alloc, inuse int64
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					caches := make([]metrics.ScrapeCache, pods)
					alloc0, inuse0 := heap()
					scrapeAll(nil)
					alloc1, inuse1 := heap()
					scrapeAll(caches)
					alloc2, inuse2 := heap()
					runtime.KeepAlive(caches)
					alloc += (alloc2 - alloc1) - (alloc1 - alloc0)
					inuse += (inuse2 - inuse1) - (inuse1 - inuse0)
					for i := range caches {
						require.Equal(b, kept, caches[i].HasKeptScrape(), "kept")
					}
				}
				b.ReportMetric(float64(alloc)/float64(b.N*pods), "heap-alloc-B/cache")
				b.ReportMetric(float64(inuse)/float64(b.N*pods), "heap-inuse-B/cache")
				b.ReportMetric(float64(readBytes(payload)), "read-B")
			})
		}
	}
}

func btoi(v bool) int {
	if v {
		return 1
	}
	return 0
}
