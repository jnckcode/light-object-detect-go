// File: web/embed.go
// Module: web — Embeds static Modern Soft UI assets directly into the Go binary.
// Inputs: static files under web/ (index.html, css/*, js/*).
// Outputs: exported Assets embed.FS consumed by cmd/server and internal/server.
// Dependencies: embed (standard library only).

package web

import "embed"

// Assets bundles the embedded HTML, CSS, and JS files for the Web UI.
//
//go:embed index.html css/* js/*
var Assets embed.FS
