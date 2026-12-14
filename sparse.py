def matchingStrings(stringList, queries):
    freq = {}

    for string in stringList:
        if string in freq:
            freq[string] += 1
        else:
            freq[string] = 1

    result = []

    for query in queries:
        result.append(freq.get(query, 0))

    return result


n = int(input())

stringList = []
for _ in range(n):
    stringList.append(input())

q = int(input())

queries = []
for _ in range(q):
    queries.append(input())

result = matchingStrings(stringList, queries)

for count in result:
    print(count)