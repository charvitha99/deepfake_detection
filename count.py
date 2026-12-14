def countingSort(arr):
    result = [0] * 100

    for num in arr:
        result[num] += 1

    return result


# Input
n = int(input("Enter number of elements: "))

print("Enter the elements:")
arr = list(map(int, input().split()))

# Output
result = countingSort(arr)

print("Frequency array:")
print(*result)