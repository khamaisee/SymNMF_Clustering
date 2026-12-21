CC = gcc
CFLAGS = -ansi -Wall -Wextra -Werror -pedantic-errors
LIBS = -lm

all: symnmf

symnmf: symnmf.c
	$(CC) $(CFLAGS) -o symnmf symnmf.c $(LIBS)

clean:
	rm -f symnmf