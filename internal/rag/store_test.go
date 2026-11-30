package rag

import (
	"context"
	"math"
	"testing"
)

func TestCosineSimilarity(t *testing.T) {
	if got := CosineSimilarity([]float32{1, 0}, []float32{1, 0}); math.Abs(got-1.0) > 1e-6 {
		t.Fatalf("identical vectors: got %v, want 1", got)
	}
	if got := CosineSimilarity([]float32{1, 0}, []float32{0, 1}); math.Abs(got) > 1e-6 {
		t.Fatalf("orthogonal vectors: got %v, want 0", got)
	}
	if got := CosineSimilarity([]float32{1, 0}, []float32{-1, 0}); math.Abs(got+1.0) > 1e-6 {
		t.Fatalf("opposite vectors: got %v, want -1", got)
	}
	if got := CosineSimilarity(nil, nil); got != 0 {
		t.Fatalf("empty vectors: got %v, want 0", got)
	}
	if got := CosineSimilarity([]float32{1}, []float32{1, 2}); got != 0 {
		t.Fatalf("mismatched vectors: got %v, want 0", got)
	}
}

func TestVectorStore_IndexAndSearch(t *testing.T) {
	ctx := context.Background()
	store := NewVectorStore(NewLocalEmbedder(64))

	docs := []Document{
		{
			ID:      "slo-1",
			Title:   "Checkout Service SLO",
			Content: "Checkout service p99 latency target is 250ms and error rate budget is 0.5 percent.",
		},
		{
			ID:      "auth-1",
			Title:   "Auth Token Rotation",
			Content: "JWT signing keys rotate every 24 hours via Vault.",
		},
		{
			ID:      "db-1",
			Title:   "Postgres Connection Pool",
			Content: "Max connections per pod is 25 with idle timeout 5 minutes.",
		},
	}

	if err := store.Index(ctx, docs); err != nil {
		t.Fatalf("Index failed: %v", err)
	}
	if store.Count() != 3 {
		t.Fatalf("Count=%d, want 3", store.Count())
	}

	results, err := store.Search(ctx, "checkout latency error rate SLO", 2)
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("len(results)=%d, want 2", len(results))
	}
	if results[0].Document.ID != "slo-1" {
		t.Fatalf("top result=%q, want slo-1", results[0].Document.ID)
	}
}
