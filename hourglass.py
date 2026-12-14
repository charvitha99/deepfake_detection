def hourglassSum(arr):
    max_sum = -63  # Minimum possible hourglass sum (-9 * 7)

    for i in range(4):
        for j in range(4):
            current_sum = (
                arr[i][j] + arr[i][j + 1] + arr[i][j + 2]
                + arr[i + 1][j + 1]
                + arr[i + 2][j] + arr[i + 2][j + 1] + arr[i + 2][j + 2]
            )
            if current_sum > max_sum:
                max_sum = current_sum

    return max_sum


# Input 6x6 array
arr = []
for _ in range(6):
    arr.append(list(map(int, input().split())))

print(hourglassSum(arr))