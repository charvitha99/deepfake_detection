# Read number of elements
n = int(input())

# Store the numbers
arr = []

for _ in range(n):
    arr.append(int(input()))

# Sort the numbers
arr.sort()

# Print the sorted numbers
for num in arr:
    print(num)