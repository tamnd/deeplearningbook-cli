// Package deeplearningbook is the library behind the dlb command line:
// the HTTP client, request shaping, and the typed data models for the
// Deep Learning book at https://www.deeplearningbook.org/.
//
// The Client here is the spine every command shares. It sets a real
// User-Agent, paces requests so a busy session stays polite, and retries the
// transient failures (429 and 5xx) that any public site throws under load.
package deeplearningbook

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// DefaultUserAgent identifies the client to deeplearningbook. A real, honest
// User-Agent is both polite and the thing most likely to keep you unblocked.
const DefaultUserAgent = "dlb/dev (+https://github.com/tamnd/deeplearningbook-cli)"

// ErrNotFound is returned when a resource cannot be found.
var ErrNotFound = errors.New("not found")

// Config holds constructor parameters.
type Config struct {
	BaseURL   string
	UserAgent string
	Rate      time.Duration
	Retries   int
	Timeout   time.Duration
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{
		BaseURL:   "https://www.deeplearningbook.org",
		UserAgent: DefaultUserAgent,
		Rate:      200 * time.Millisecond,
		Retries:   5,
		Timeout:   30 * time.Second,
	}
}

// Chapter is a single entry in the Deep Learning book table of contents.
type Chapter struct {
	Part  string `json:"part"`
	Title string `json:"title"`
	URL   string `json:"url"`
}

// Client talks to deeplearningbook over HTTP.
type Client struct {
	httpClient *http.Client
	baseURL    string
	userAgent  string
	rate       time.Duration
	retries    int
	mu         sync.Mutex
	last       time.Time
}

// NewClient returns a Client with the given config.
func NewClient(cfg Config) *Client {
	return &Client{
		httpClient: &http.Client{Timeout: cfg.Timeout},
		baseURL:    strings.TrimRight(cfg.BaseURL, "/"),
		userAgent:  cfg.UserAgent,
		rate:       cfg.Rate,
		retries:    cfg.Retries,
	}
}

// Get fetches url and returns the response body. It paces and retries according
// to the client's settings. The caller owns nothing extra; the body is read
// fully and closed here.
func (c *Client) Get(ctx context.Context, url string) ([]byte, error) {
	var lastErr error
	for attempt := 0; attempt <= c.retries; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(backoff(attempt)):
			}
		}
		body, retry, err := c.do(ctx, url)
		if err == nil {
			return body, nil
		}
		lastErr = err
		if !retry {
			return nil, err
		}
	}
	return nil, fmt.Errorf("get %s: %w", url, lastErr)
}

func (c *Client) do(ctx context.Context, url string) (body []byte, retry bool, err error) {
	c.pace()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, false, err
	}
	req.Header.Set("User-Agent", c.userAgent)
	req.Header.Set("Accept", "text/html")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, true, err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
		return nil, true, fmt.Errorf("http %d", resp.StatusCode)
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil, false, ErrNotFound
	}
	if resp.StatusCode != http.StatusOK {
		return nil, false, fmt.Errorf("http %d", resp.StatusCode)
	}

	b, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, true, err
	}
	return b, false, nil
}

// pace blocks until at least Rate has passed since the previous request.
func (c *Client) pace() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.rate <= 0 {
		return
	}
	if wait := c.rate - time.Since(c.last); wait > 0 {
		time.Sleep(wait)
	}
	c.last = time.Now()
}

func backoff(attempt int) time.Duration {
	d := time.Duration(attempt) * 500 * time.Millisecond
	if d > 5*time.Second {
		d = 5 * time.Second
	}
	return d
}

// Contents fetches the main page and returns all chapters in order.
// It uses stdlib strings only — no x/net/html.
// limit <= 0 returns all chapters.
func (c *Client) Contents(ctx context.Context, limit int) ([]Chapter, error) {
	body, err := c.Get(ctx, c.baseURL+"/")
	if err != nil {
		return nil, fmt.Errorf("contents: %w", err)
	}
	chapters := parseContents(string(body), c.baseURL)
	if limit > 0 && limit < len(chapters) {
		chapters = chapters[:limit]
	}
	return chapters, nil
}

// parseContents extracts chapters from the Deep Learning book homepage HTML.
//
// The page structure uses nested <ul> lists:
//
//	<li> <a href="contents/intro.html">1 Introduction</a></li>
//	<li> <a href="contents/part_basics.html">Part I: Applied Math...</a></li>
//	  <ul>
//	    <li> <a href="contents/linear_algebra.html">2 Linear Algebra</a></li>
//	    ...
//	  </ul>
//
// Parts are identified by "Part I:", "Part II:", "Part III:" in the link text.
// Front matter items (TOC, Acknowledgements, Notation, Introduction) get "Frontmatter".
// The Bibliography and Index get "Backmatter".
func parseContents(html, baseURL string) []Chapter {
	var chapters []Chapter
	currentPart := "Frontmatter"

	lines := strings.Split(html, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)

		// Only look at lines that have an <a href="contents/..."> link
		if !strings.Contains(line, `href="contents/`) {
			continue
		}

		href := extractAttr(line, "href")
		if href == "" {
			continue
		}

		title := extractTagText(line, "a")
		if title == "" {
			continue
		}

		// Check if this is a Part heading — update current part and skip
		if strings.HasPrefix(title, "Part I:") || strings.HasPrefix(title, "Part II:") || strings.HasPrefix(title, "Part III:") {
			currentPart = extractPartName(title)
			continue
		}

		// Detect back matter by slug
		if strings.Contains(href, "bib.html") || strings.Contains(href, "index-") {
			currentPart = "Backmatter"
		}

		// Build full URL
		fullURL := baseURL + "/" + href

		chapters = append(chapters, Chapter{
			Part:  currentPart,
			Title: title,
			URL:   fullURL,
		})
	}
	return chapters
}

// extractPartName turns "Part I: Applied Math and Machine Learning Basics" into
// "Applied Math and Machine Learning Basics".
func extractPartName(s string) string {
	i := strings.Index(s, ": ")
	if i < 0 {
		return s
	}
	return strings.TrimSpace(s[i+2:])
}

// Search filters Contents by query string (case-insensitive title or part match).
// limit <= 0 returns all matching chapters.
func (c *Client) Search(ctx context.Context, query string, limit int) ([]Chapter, error) {
	all, err := c.Contents(ctx, 0)
	if err != nil {
		return nil, err
	}
	q := strings.ToLower(query)
	var out []Chapter
	for _, ch := range all {
		if strings.Contains(strings.ToLower(ch.Title), q) ||
			strings.Contains(strings.ToLower(ch.Part), q) {
			out = append(out, ch)
			if limit > 0 && len(out) >= limit {
				break
			}
		}
	}
	return out, nil
}

// extractAttr returns the value of the first occurrence of attr="..." in s.
func extractAttr(s, attr string) string {
	needle := attr + `="`
	i := strings.Index(s, needle)
	if i < 0 {
		return ""
	}
	s = s[i+len(needle):]
	j := strings.Index(s, `"`)
	if j < 0 {
		return ""
	}
	return s[:j]
}

// extractTagText returns the text content of the first <tag>...</tag> in s.
func extractTagText(s, tag string) string {
	open := "<" + tag
	i := strings.Index(s, open)
	if i < 0 {
		return ""
	}
	s = s[i:]
	j := strings.Index(s, ">")
	if j < 0 {
		return ""
	}
	s = s[j+1:]
	close := "</" + tag + ">"
	k := strings.Index(s, close)
	if k < 0 {
		return ""
	}
	return strings.TrimSpace(s[:k])
}
