package deeplearningbook_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tamnd/deeplearningbook-cli/deeplearningbook"
)

// minimalHTML is a trimmed replica of the real homepage structure.
const minimalHTML = `<!DOCTYPE html>
<html>
<body>
<h2>Deep Learning</h2>
<ul>
  <li> <a href="contents/TOC.html">Table of Contents</a></li>
  <li> <a href="contents/acknowledgements.html">Acknowledgements</a></li>
  <li> <a href="contents/notation.html">Notation</a></li>
  <li> <a href="contents/intro.html">1 Introduction</a></li>
  <li> <a href="contents/part_basics.html">Part I: Applied Math and Machine Learning Basics</a></li>
   <ul>
   <li> <a href="contents/linear_algebra.html">2 Linear Algebra</a></li>
   <li> <a href="contents/prob.html">3 Probability and Information Theory</a></li>
   </ul>
  <li> <a href="contents/part_practical.html">Part II: Modern Practical Deep Networks</a></li>
   <ul>
   <li> <a href="contents/mlp.html">6 Deep Feedforward Networks</a></li>
   </ul>
  <li> <a href="contents/part_research.html">Part III: Deep Learning Research</a></li>
   <ul>
   <li> <a href="contents/linear_factors.html">13 Linear Factor Models</a></li>
   </ul>
</ul>
<li> <a href="contents/bib.html">Bibliography</a></li>
<li> <a href="contents/index-.html">Index</a></li>
</body>
</html>`

func newTestServer(t *testing.T, body string) (*httptest.Server, *deeplearningbook.Client) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") == "" {
			t.Error("request carried no User-Agent")
		}
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)

	cfg := deeplearningbook.DefaultConfig()
	cfg.BaseURL = srv.URL
	cfg.Rate = 0
	c := deeplearningbook.NewClient(cfg)
	return srv, c
}

func TestContents(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	chapters, err := c.Contents(context.Background(), 0)
	if err != nil {
		t.Fatalf("Contents: %v", err)
	}
	// TOC, Acknowledgements, Notation, Introduction, Linear Algebra,
	// Probability, Deep Feedforward Networks, Linear Factor Models, Bibliography, Index
	if len(chapters) != 10 {
		t.Fatalf("got %d chapters, want 10; titles: %v", len(chapters), titlesOf(chapters))
	}
}

func TestContentsLimit(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	chapters, err := c.Contents(context.Background(), 3)
	if err != nil {
		t.Fatalf("Contents: %v", err)
	}
	if len(chapters) != 3 {
		t.Fatalf("got %d chapters with limit=3, want 3", len(chapters))
	}
}

func TestContentsPartAssignment(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	chapters, err := c.Contents(context.Background(), 0)
	if err != nil {
		t.Fatalf("Contents: %v", err)
	}

	// First few are Frontmatter
	if chapters[0].Part != "Frontmatter" {
		t.Errorf("chapters[0].Part = %q, want Frontmatter", chapters[0].Part)
	}
	// Find "2 Linear Algebra" — should be Part I
	for _, ch := range chapters {
		if ch.Title == "2 Linear Algebra" {
			if ch.Part != "Applied Math and Machine Learning Basics" {
				t.Errorf("Linear Algebra part = %q, want Applied Math and Machine Learning Basics", ch.Part)
			}
		}
		if ch.Title == "6 Deep Feedforward Networks" {
			if ch.Part != "Modern Practical Deep Networks" {
				t.Errorf("Deep Feedforward Networks part = %q, want Modern Practical Deep Networks", ch.Part)
			}
		}
		if ch.Title == "13 Linear Factor Models" {
			if ch.Part != "Deep Learning Research" {
				t.Errorf("Linear Factor Models part = %q, want Deep Learning Research", ch.Part)
			}
		}
	}
}

func TestContentsURLs(t *testing.T) {
	srv, c := newTestServer(t, minimalHTML)

	chapters, err := c.Contents(context.Background(), 0)
	if err != nil {
		t.Fatalf("Contents: %v", err)
	}
	for _, ch := range chapters {
		if !strings.HasPrefix(ch.URL, srv.URL) {
			t.Errorf("chapter %q URL %q does not start with base URL %q", ch.Title, ch.URL, srv.URL)
		}
		if !strings.HasSuffix(ch.URL, ".html") {
			t.Errorf("chapter %q URL %q does not end with .html", ch.Title, ch.URL)
		}
	}
}

func TestSearch(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	hits, err := c.Search(context.Background(), "algebra", 0)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 1 {
		t.Fatalf("Search(algebra): got %d hits, want 1", len(hits))
	}
	if hits[0].Title != "2 Linear Algebra" {
		t.Errorf("hit title = %q, want 2 Linear Algebra", hits[0].Title)
	}
}

func TestSearchLimit(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	hits, err := c.Search(context.Background(), "a", 2)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) > 2 {
		t.Errorf("Search with limit=2 returned %d hits", len(hits))
	}
}

func TestSearchNoResults(t *testing.T) {
	_, c := newTestServer(t, minimalHTML)

	hits, err := c.Search(context.Background(), "zzznomatch", 0)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(hits) != 0 {
		t.Errorf("expected 0 hits for no-match query, got %d", len(hits))
	}
}

func TestGetRetriesOn503(t *testing.T) {
	var hits int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		if hits < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		_, _ = w.Write([]byte("recovered"))
	}))
	defer srv.Close()

	cfg := deeplearningbook.DefaultConfig()
	cfg.BaseURL = srv.URL
	cfg.Rate = 0
	cfg.Retries = 5
	c := deeplearningbook.NewClient(cfg)

	body, err := c.Get(context.Background(), srv.URL+"/test")
	if err != nil {
		t.Fatal(err)
	}
	if string(body) != "recovered" {
		t.Errorf("body = %q after retries", body)
	}
	if hits != 3 {
		t.Errorf("server saw %d hits, want 3", hits)
	}
}

func TestGetUserAgent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ua := r.Header.Get("User-Agent")
		if ua == "" {
			t.Error("request carried no User-Agent")
		}
		if !strings.Contains(ua, "dlb") {
			t.Errorf("User-Agent %q does not contain dlb", ua)
		}
		_, _ = w.Write([]byte("ok"))
	}))
	defer srv.Close()

	cfg := deeplearningbook.DefaultConfig()
	cfg.BaseURL = srv.URL
	cfg.Rate = 0
	c := deeplearningbook.NewClient(cfg)

	_, err := c.Get(context.Background(), srv.URL)
	if err != nil {
		t.Fatal(err)
	}
}

func titlesOf(chapters []deeplearningbook.Chapter) []string {
	out := make([]string, len(chapters))
	for i, ch := range chapters {
		out[i] = ch.Title
	}
	return out
}
