import random

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchviz import make_dot


data=[]
for _ in range(1000):
    a=random.uniform(0,1)
    b=random.uniform(0,1)
    x=[a,b]
    label1=1 if a>b else 0
    label2=1 if (a+b)>1 else 0
    label3=1 if abs(a-b)<0.3 else 0
    target=[label1,label2,label3]
    data.append((x,target))

x_list=[]
y_list=[]
for pair in data:
    x_list.append(pair[0])
    y_list.append(pair[1])

x=torch.tensor(x_list,dtype=torch.float32)
y=torch.tensor(y_list,dtype=torch.long)
dummy_input=torch.tensor([[0.5,0.2]],dtype=torch.float32)

class GreaterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1=nn.Linear(2,16)
        self.hidden2 = nn.Linear(16, 16)
        self.out1=nn.Linear(16,2)
        self.out2 = nn.Linear(16, 2)
        self.out3 = nn.Linear(16, 2)
    def forward(self,x):
        x=torch.tanh(self.hidden1(x))
        x=torch.tanh(self.hidden2(x))
        return self.out1(x), self.out2(x), self.out3(x)

model=GreaterNet()
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.01)
losses = []

# for computation graph(dummy training)
out1, out2, out3 = model(dummy_input)
dummy_target = torch.tensor([1], dtype=torch.long)
loss1 = criterion(out1, dummy_target)
loss2 = criterion(out2, dummy_target)
loss3 = criterion(out3, dummy_target)
total_loss = loss1 + loss2 + loss3

dot=make_dot(total_loss, params=dict(model.named_parameters()))
dot.format="png"
dot.render("multitasking nn graph", cleanup=True)

for epoch in range(1000):
    out1, out2, out3=model(x)
    loss1=criterion(out1, y[:, 0])
    loss2=criterion(out2, y[:, 1])
    loss3=criterion(out3, y[:, 2])
    total_loss=loss1+loss2+loss3
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    losses.append(total_loss.item())

    if epoch % 100 == 0:
        print(f"Epoch{epoch},Loss:{total_loss.item():.6f}")


a = float(input("Enter first number: "))
b = float(input("Enter second number: "))
inp = torch.tensor([[a, b]], dtype=torch.float32)
out1, out2, out3=model(inp)
pred1=torch.argmax(out1, dim=1).item()
pred2=torch.argmax(out2, dim=1).item()
pred3=torch.argmax(out3, dim=1).item()
print("Task 1 (Greater?):", pred1)
print("Task 2 (Sum > 1?):", pred2)
print("Task 3 (Square-like?):", pred3)

plt.plot(losses)
plt.title("Training Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()









