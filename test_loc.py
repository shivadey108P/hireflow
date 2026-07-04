import os

dir = os.listdir('data')

files = [f"data/{file}" for file in dir]
print(os.path.basename(files[0]))