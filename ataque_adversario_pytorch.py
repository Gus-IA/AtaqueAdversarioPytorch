import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

# lista de los valores de epsilon
epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

# ruta al modelo preentrenado
pretrained_model = "lenet_mnist_model.pth"

# generamos una semilla aleatoria
torch.manual_seed(42)


# modelo a atacar
# dos capas convolucionales
# dropout que apaga aleatoriamente neuronas para evitar el overfiting
# hasta tener una salida de 10 clases
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    # flujo de datos
    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


# dataloader
test_loader = torch.utils.data.DataLoader(
    datasets.MNIST(
        "../data",
        train=False,
        download=True,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        ),
    ),
    batch_size=1,
    shuffle=True,
)

# uso de la gpu
device = (
    torch.accelerator.current_accelerator().type
    if torch.accelerator.is_available()
    else "cpu"
)

# enviamos la red a la gpu
model = Net().to(device)

# cargamos el modelo preentrenado
model.load_state_dict(
    torch.load(pretrained_model, map_location=device, weights_only=True)
)

# inicializamos el modelo en evaluación
model.eval()


# ataque fgsm al modelo
def fgsm_attack(image, epsilon, data_grad):
    # coge el signo del gradiente
    sign_data_grad = data_grad.sign()
    # genera una imagen perturbada
    perturbed_image = image + epsilon * sign_data_grad
    # normalizamos la imagen
    perturbed_image = torch.clamp(perturbed_image, 0, 1)

    return perturbed_image


def denorm(batch, mean=[0.1307], std=[0.3081]):
    # mean y std son valores usados al normalizar las imágenes
    # convertir a tensores y los enviamos a la gpu
    if isinstance(mean, list):
        mean = torch.tensor(mean).to(device)
    if isinstance(std, list):
        std = torch.tensor(std).to(device)

    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)


def test(model, device, test_loader, epsilon):

    correct = 0  # contador predicciones
    adv_examples = []  # lista de ejemplos adversarios

    for data, target in test_loader:  # recoremos el dataset

        data, target = data.to(device), target.to(device)  # enviamos los datos a la gpu
        data.requires_grad = True

        # predicción inicial
        output = model(data)
        init_pred = output.max(1, keepdim=True)[1]

        # saltar si el modelo se equivoca sin perturbación
        if init_pred.item() != target.item():
            continue

        # calculo de pérdida y gradiente
        loss = F.nll_loss(output, target)
        model.zero_grad()
        loss.backward()
        data_grad = data.grad.data

        # desnormalizar la imagen
        data_denorm = denorm(data)

        # llamamo a la función del ataque para generar la imagen perturbada
        perturbed_data = fgsm_attack(data_denorm, epsilon, data_grad)

        # volvemos a normalizar la imagen
        perturbed_data_normalized = transforms.Normalize((0.1307,), (0.3081,))(
            perturbed_data
        )

        output = model(perturbed_data_normalized)

        # predicción
        final_pred = output.max(1, keepdim=True)[1]
        if final_pred.item() == target.item():  # si sigue siendo correcta
            correct += 1

            # guardamos ejemplos de imagenes originales que el modelo clasifica correctamente
            if epsilon == 0 and len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))
        else:
            # guardamos ejemplos adversarios
            if len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred.item(), final_pred.item(), adv_ex))

    final_acc = correct / float(len(test_loader))
    print(
        f"Epsilon: {epsilon}\tTest Accuracy = {correct} / {len(test_loader)} = {final_acc}"
    )

    return final_acc, adv_examples


# guardamos accuracy y ejemplos
accuracies = []
examples = []

# ejecutamos el test adversario
for eps in epsilons:
    acc, ex = test(model, device, test_loader, eps)
    accuracies.append(acc)
    examples.append(ex)

# mostramos los resultados de accuracy y epsilon
plt.figure(figsize=(5, 5))
plt.plot(epsilons, accuracies, "*-")
plt.yticks(np.arange(0, 1.1, step=0.1))
plt.xticks(np.arange(0, 0.35, step=0.05))
plt.title("Accuracy vs Epsilon")
plt.xlabel("Epsilon")
plt.ylabel("Accuracy")
plt.show()

# ejemplos visuales adversarios
cnt = 0
plt.figure(figsize=(8, 10))
for i in range(len(epsilons)):
    for j in range(len(examples[i])):
        cnt += 1
        plt.subplot(len(epsilons), len(examples[0]), cnt)
        plt.xticks([], [])
        plt.yticks([], [])
        if j == 0:
            plt.ylabel(f"Eps: {epsilons[i]}", fontsize=14)
        orig, adv, ex = examples[i][j]
        plt.title(f"{orig} -> {adv}")
        plt.imshow(ex, cmap="gray")
plt.tight_layout()
plt.show()
