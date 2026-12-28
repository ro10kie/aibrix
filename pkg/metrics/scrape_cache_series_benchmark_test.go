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

package metrics

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// serveBody serves body and returns the endpoint, the fetcher and the names the fetch asks for.
func serveBody(b *testing.B, body string) (string, *EngineMetricsFetcher, []string) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(body))
	}))
	b.Cleanup(server.Close)
	ef := NewEngineMetricsFetcher()
	requested := ef.getAvailableMetricsForEngine(EngineNameVLLM)
	sort.Strings(requested)
	return strings.TrimPrefix(server.URL, "http://"), ef, requested
}

// labelCounters returns a counter family named name with n series of k labels each: a handler of
// its own, then l<j>="v<j>", and the value 1.
func labelCounters(name string, n, k int) string {
	var b strings.Builder
	b.WriteString("# TYPE " + name + " counter\n")
	for i := 0; i < n; i++ {
		fmt.Fprintf(&b, "%s{handler=\"/route/%d\"", name, i)
		for j := 1; j < k; j++ {
			fmt.Fprintf(&b, ",l%d=\"v%d\"", j, j)
		}
		b.WriteString("} 1\n")
	}
	return b.String()
}

// BenchmarkScrapeCacheMemoryOfSeries is BenchmarkScrapeCacheMemory on bodies of series of the
// kind requestCounters makes: just under, at and one over maxKeptScrapeSeries. Two more bodies
// have maxKeptScrapeSeries series with 12 and 21 labels each, whose heap the limit does not
// bound.
func BenchmarkScrapeCacheMemoryOfSeries(b *testing.B) {
	const pods = 100
	type body struct {
		name, text string
		kept       bool
	}
	var bodies []body
	for _, n := range []int{937, maxKeptScrapeSeries, maxKeptScrapeSeries + 1} {
		bodies = append(bodies, body{fmt.Sprintf("series=%d", n), requestCounters("http_requests_total", n), n <= maxKeptScrapeSeries})
	}
	for _, k := range []int{12, 21} {
		text := labelCounters("http_requests_total", maxKeptScrapeSeries, k)
		require.LessOrEqual(b, len(text), maxKeptScrapeLines)
		bodies = append(bodies, body{fmt.Sprintf("series=%d,labels=%d", maxKeptScrapeSeries, k), text, true})
	}
	for _, s := range bodies {
		b.Run(s.name, func(b *testing.B) {
			endpoint, ef, requested := serveBody(b, s.text)
			heap := func() (alloc, inuse int64) {
				runtime.GC()
				var ms runtime.MemStats
				runtime.ReadMemStats(&ms)
				return int64(ms.HeapAlloc), int64(ms.HeapInuse)
			}
			scrapeAll := func(caches []ScrapeCache) {
				for i := 0; i < pods; i++ {
					var cache *ScrapeCache
					if caches != nil {
						cache = &caches[i]
					}
					_, err := ef.FetchAllTypedMetricsWithCache(context.Background(), endpoint, EngineNameVLLM, "pod", requested, cache)
					require.NoError(b, err)
				}
			}

			var alloc, inuse int64
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				caches := make([]ScrapeCache, pods)
				alloc0, inuse0 := heap()
				scrapeAll(nil)
				alloc1, inuse1 := heap()
				scrapeAll(caches)
				alloc2, inuse2 := heap()
				require.Equal(b, s.kept, caches[0].HasKeptScrape())
				runtime.KeepAlive(caches)
				alloc += (alloc2 - alloc1) - (alloc1 - alloc0)
				inuse += (inuse2 - inuse1) - (inuse1 - inuse0)
			}
			b.ReportMetric(float64(alloc)/float64(b.N*pods), "heap-alloc-B/cache")
			b.ReportMetric(float64(inuse)/float64(b.N*pods), "heap-inuse-B/cache")
		})
	}
}

// BenchmarkScrapeOverTheSeriesLimit fetches a body of 1,861 series of http_requests_total, which
// is under the bound on the lines and over the limit on the series: with a cache, with a closed
// cache and without a cache.
func BenchmarkScrapeOverTheSeriesLimit(b *testing.B) {
	body := requestCounters("http_requests_total", 1861)
	require.Less(b, len(body), maxKeptScrapeLines)
	endpoint, ef, requested := serveBody(b, body)
	for _, mode := range []string{"cache", "closed", "none"} {
		b.Run("cache="+mode, func(b *testing.B) {
			var cache ScrapeCache
			scrapeCache := &cache
			switch mode {
			case "closed":
				cache.Close()
			case "none":
				scrapeCache = nil
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := ef.FetchAllTypedMetricsWithCache(context.Background(), endpoint, EngineNameVLLM, "pod", requested, scrapeCache)
				if err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			require.False(b, cache.HasKeptScrape())
		})
	}
}
