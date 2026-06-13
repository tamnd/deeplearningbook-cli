package cli

import (
	"errors"

	"github.com/tamnd/deeplearningbook-cli/deeplearningbook"
)

func isNotFound(err error) bool {
	return errors.Is(err, deeplearningbook.ErrNotFound)
}
