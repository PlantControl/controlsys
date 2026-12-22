package controlsys

import (
	"context"
	"fmt"
)

// A numerical retry can turn a failed solve into a value with a warning.
// Cancellation takes precedence even when the inner error was replaced.
func runResponse[T any](ctx context.Context, op string, run func() (*T, error)) (*T, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%s: nil context: %w", op, ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resp, err := run()
	if canceled := ctx.Err(); canceled != nil {
		return nil, canceled
	}
	return resp, err
}

func sampleContextErr(ctx context.Context, sample int) error {
	if sample%32 == 0 {
		return ctx.Err()
	}
	return nil
}
