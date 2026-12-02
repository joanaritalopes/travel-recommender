s = "([{}])"

closeToOpen = { ")" : "(", "]" : "[", "}" : "{" }
stack = []

for close in s:
    if close in closeToOpen:
        print(close, closeToOpen[close])