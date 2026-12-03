import numpy as np
import torch

# 方法1
X = torch.normal(0,1,(1000,2))
true_w = torch.tensor([2.,-3.4])
true_b = 4.2
y = X@true_w+true_b+torch.normal(0,0.01,(1000,))
batch_size = 10
lr = 0.03
epochs = 3

def model(X,w,b):
    return X@w+b

def loss(y_pred,y):
    return (y-y_pred)**2/2

def data_iter(X,y,batch_size):
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))

    for i in range(0,len(X),batch_size):
        batch_indices = torch.tensor(indices[i:min(i+batch_size,len(X))])
        yield X[batch_indices],y[batch_indices]

def sgd(params,lr,batch_size):
    with torch.no_grad():
        for param in params:
            param-=lr*param.grad/batch_size
            param.grad.zero_()

w = torch.normal(0,0.01,(2,),requires_grad = True)
b = torch.zeros(1,requires_grad = True)
for epoch in range(epochs):
    for features,labels in data_iter(X,y,batch_size):
        loss(model(features,w,b),labels).sum().backward()
        sgd([w,b],lr,batch_size)
    with torch.no_grad():
        train_loss = loss(model(X,w,b),y).mean()
        print(f"epoch {epoch+1},loss {train_loss}")
        print(w,b)

# 方法2
# 生成数据集
# def synthetic_data(w,b,num_examples):
#     # torch.manual_seed(42)
#     X = torch.normal(0,1,(num_examples,len(w)))
#     y = X@w+b
#     y+=torch.normal(0,0.01,y.shape)
#     return X,y.reshape(-1,1)

# true_w = torch.tensor([2,-3.4]) # torch里面创建整数为64位，浮点数为32位，torch的矩阵运算必须类型一致，numpy只用位数一致
# true_b = 4.2
# features,labels = synthetic_data(true_w,true_b,1000)

# # 分成batch
# def data_iter(batch_size,features,labels):
#     num_examples = len(features)
#     rng = np.random.default_rng(42)
#     indices = rng.permutation(num_examples)
#     for i in range(0,num_examples,batch_size):
#         batch_indices = torch.tensor(indices[i:min(i+batch_size,num_examples)])
#         yield features[batch_indices],labels[batch_indices]

# # 读取数据集
# # batch_size = 10

# # for X, y in data_iter(batch_size, features, labels):
# #     print(X, '\n', y)
# #     break

# # 初始化模型参数
# torch.manual_seed(42)
# w = torch.normal(0,0.01,(2,1),requires_grad=True)
# b = torch.zeros(1,requires_grad=True)

# # 定义模型
# def linear_regression(X,w,b):
#     return X@w+b

# # 定义损失函数
# def squared_loss(y_hat,y):
#     return (y-y_hat)**2/2

# # 定义优化算法
# def sgd(params,lr,batch_size):
#     with torch.no_grad():
#         for param in params:
#             param -= lr*param.grad/batch_size
#             param.grad.zero_()

# # 超参数
# lr = 0.03
# num_epochs = 3
# batch_size = 10

# # 训练
# for epoch in range(num_epochs):
#     for X,y in data_iter(batch_size,features,labels):
#         l = squared_loss(linear_regression(X,w,b),y)
#         l.sum().backward()
#         sgd([w,b],lr,batch_size)
#     with torch.no_grad():
#         train_l = squared_loss(linear_regression(features,w,b),labels)
#         print(f"epoch {epoch+1},loss {float(train_l.mean()):f}")
# print(linear_regression(features,w,b).shape)

# # 误差
# print(f"w的估计误差：{true_w-w.reshape(true_w.shape)}")
# print(f"b的估计误差：{true_b-b}")