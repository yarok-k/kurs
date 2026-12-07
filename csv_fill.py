import csv
import random

c0 = []
c1 = []
c2 = []
for i in range(1200):
    c0.append((random.uniform(0.0,20.0), random.uniform(0.0,30.0)))

for i in range(1200):
    c1.append((random.uniform(21.0,40.0), random.uniform(31.0,60.0)))

for i in range(1200):
    c2.append((random.uniform(-40.0,-1.0), random.uniform(-10.0,-1.0)))

with open("dataset.csv", "w", newline="",encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["X","Y","P"])
    for x,y in c0:
        writer.writerow([x,y,0])
    for x,y in c1:
        writer.writerow([x,y,1])
    for x,y in c2:
        writer.writerow([x,y,2])
