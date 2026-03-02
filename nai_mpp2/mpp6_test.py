"""Read in a natural number n. Print out all binary vectors of length n."""
from itertools import product
BINARY_DIGITS = [0,1]
n = int(input("Enter a natural number: "))
for bits in product(BINARY_DIGITS, repeat=n):
    print(''.join(map(str, bits)))