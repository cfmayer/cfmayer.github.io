// Lesson 3. A layer as one matrix-vector product.
// Run from this folder: dotnet run

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

string F(double x) => Matrix.F(x);

double Relu(double z) => z > 0 ? z : 0;

void Products(string label, Matrix left, Matrix right, int col)
{
    Console.WriteLine(label);
    for (int row = 0; row < left.Rows; row++)
    {
        double sum = 0;
        for (int k = 0; k < left.Cols; k++)
        {
            double prod = left.At(row, k) * right.At(k, col);
            sum += prod;
            Console.WriteLine(
                "  row " + row + ": " + F(left.At(row, k)) + " * " + F(right.At(k, col)) + " = " + F(prod));
        }
        Console.WriteLine("  row " + row + " sum = " + F(sum));
    }
}

void Shapes(Matrix left, Matrix right)
{
    Console.WriteLine("  " + left.ShapeText() + " times " + right.ShapeText());
    if (left.LinesUpWith(right))
    {
        Console.WriteLine("  inner " + left.Cols + " matches " + right.Rows);
        Console.WriteLine("  result shape " + left.Rows + "x" + right.Cols);
    }
    else
    {
        Console.WriteLine("  inner " + left.Cols + " and " + right.Rows + " differ");
        Console.WriteLine("  no product");
    }
}

bool Same(Matrix a, Matrix b)
{
    if (a.Rows != b.Rows || a.Cols != b.Cols) return false;
    for (int row = 0; row < a.Rows; row++)
    {
        for (int col = 0; col < a.Cols; col++)
        {
            if (a.At(row, col) != b.At(row, col)) return false;
        }
    }
    return true;
}

Console.WriteLine("Dot product");
Console.WriteLine("  weight 1 * input 1 = " + F(1 * 1.0));
Console.WriteLine("  weight 0 * input 2 = " + F(0 * 2.0));
Console.WriteLine("  dot product = " + F(1 * 1.0 + 0 * 2.0));

// Lesson 3 hidden layer. Each row of W is one neuron.
Matrix hiddenW = Matrix.FromRows(
    [1, 0],
    [0, 1],
    [0.5, 0.5]);
Matrix x = Matrix.FromRows(
    [1],
    [2]);
Matrix hiddenBias = Matrix.FromRows(
    [0],
    [-3],
    [0]);

Console.WriteLine("Hidden layer, one matrix times one vector");
hiddenW.Write("W");
x.Write("x");
Products("products", hiddenW, x, 0);
Matrix wx = hiddenW.Multiply(x);
wx.Write("Wx");
hiddenBias.Write("bias");
Matrix zHidden = wx.Add(hiddenBias);
Console.WriteLine("z = Wx + bias");
for (int row = 0; row < zHidden.Rows; row++)
{
    double left = wx.At(row, 0);
    double bias = hiddenBias.At(row, 0);
    string biasText = bias < 0 ? "(" + F(bias) + ")" : F(bias);
    Console.WriteLine("  " + F(left) + " + " + biasText + " = " + F(zHidden.At(row, 0)));
}
Matrix aHidden = zHidden.Map(Relu);
Console.WriteLine("ReLU, element by element");
for (int row = 0; row < aHidden.Rows; row++)
{
    Console.WriteLine("  ReLU(" + F(zHidden.At(row, 0)) + ") = " + F(aHidden.At(row, 0)));
}
Matrix lesson3Hidden = Matrix.FromRows([1], [0], [1.5]);
Console.WriteLine("matches lesson 3 hidden outputs: " + (Same(aHidden, lesson3Hidden) ? "yes" : "no"));

Matrix outputW = Matrix.FromRows([2, 5, -1]);
Matrix outputBias = Matrix.FromRows([1]);
Console.WriteLine("Output layer");
outputW.Write("W");
aHidden.Write("a");
Products("products", outputW, aHidden, 0);
Matrix outputWx = outputW.Multiply(aHidden);
double outputZ = outputWx.At(0, 0) + outputBias.At(0, 0);
Console.WriteLine("  " + F(outputWx.At(0, 0)) + " + " + F(outputBias.At(0, 0)) + " = " + F(outputZ));
Console.WriteLine("  ReLU(" + F(outputZ) + ") = " + F(Relu(outputZ)));
Console.WriteLine("matches lesson 3 network output: " + (Relu(outputZ) == 1.5 ? "yes" : "no"));
Console.WriteLine("multiplications for one input = " + (hiddenW.Rows * hiddenW.Cols));

Console.WriteLine("Batch of two columns");
Matrix batch = Matrix.FromRows(
    [1, 0],
    [2, 1]);
batch.Write("X");
Matrix batchWx = hiddenW.Multiply(batch);
for (int col = 0; col < batch.Cols; col++)
{
    Products("column " + col, hiddenW, batch, col);
}
Matrix batchZ = batchWx.AddToEachColumn(hiddenBias);
batchZ.Write("z = WX + bias");
Matrix batchA = batchZ.Map(Relu);
batchA.Write("ReLU");
int batchMultiplies = hiddenW.Rows * hiddenW.Cols * batch.Cols;
Console.WriteLine("multiplications = " + hiddenW.Rows + " * " + hiddenW.Cols + " * " + batch.Cols + " = " + batchMultiplies);

Console.WriteLine("Shapes");
Shapes(hiddenW, x);
Matrix bad = Matrix.FromRows([1], [2], [3]);
Shapes(hiddenW, bad);
Shapes(hiddenW, batch);

Console.WriteLine("XOR forward, matrix form");
Matrix xorW = Matrix.FromRows(
    [0.5, 0.5],
    [-0.5, 0.5]);
Matrix xorBias = Matrix.FromRows(
    [0.5],
    [1]);
Matrix xorX = Matrix.FromRows(
    [1],
    [0]);
xorW.Write("hidden W");
xorX.Write("x");
Products("hidden products", xorW, xorX, 0);
Matrix xorWx = xorW.Multiply(xorX);
Matrix xorZ = xorWx.Add(xorBias);
Console.WriteLine("z = Wx + bias");
Console.WriteLine("  " + F(xorWx.At(0, 0)) + " + " + F(xorBias.At(0, 0)) + " = " + F(xorZ.At(0, 0)));
Console.WriteLine("  " + F(xorWx.At(1, 0)) + " + " + F(xorBias.At(1, 0)) + " = " + F(xorZ.At(1, 0)));
Matrix xorA = xorZ.Map(Relu);
Console.WriteLine("ReLU");
Console.WriteLine("  ReLU(" + F(xorZ.At(0, 0)) + ") = " + F(xorA.At(0, 0)));
Console.WriteLine("  ReLU(" + F(xorZ.At(1, 0)) + ") = " + F(xorA.At(1, 0)));
Matrix xorV = Matrix.FromRows([0.5, 0.5]);
Matrix xorOutBias = Matrix.FromRows([0]);
Products("output products", xorV, xorA, 0);
double outP0 = xorV.At(0, 0) * xorA.At(0, 0);
double outP1 = xorV.At(0, 1) * xorA.At(1, 0);
double y = outP0 + outP1 + xorOutBias.At(0, 0);
Console.WriteLine("  y = " + F(outP0) + " + " + F(outP1) + " + " + F(xorOutBias.At(0, 0)) + " = " + F(y));
double target = 1;
double dLdY = y - target;
double loss = 0.5 * dLdY * dLdY;
Console.WriteLine("  prediction - target = " + F(y) + " - " + F(target) + " = " + F(dLdY));
Console.WriteLine("  loss = 0.5 * " + F(dLdY * dLdY) + " = " + F(loss));
Console.WriteLine("XOR forward matches y = 0.75 and loss = 0.03125: " + (y == 0.75 && loss == 0.03125 ? "yes" : "no"));

Console.WriteLine("Parameter counts");
int hiddenParams = hiddenW.Rows * hiddenW.Cols + hiddenBias.Rows;
int outputParams = outputW.Rows * outputW.Cols + outputBias.Rows;
Console.WriteLine("  hidden weights = " + hiddenW.Rows + " * " + hiddenW.Cols + " = " + (hiddenW.Rows * hiddenW.Cols));
Console.WriteLine("  hidden biases = " + hiddenBias.Rows);
Console.WriteLine("  hidden parameters = " + hiddenParams);
Console.WriteLine("  output parameters = " + outputParams);
Console.WriteLine("  network total = " + (hiddenParams + outputParams));
int xorParams = xorW.Rows * xorW.Cols + xorBias.Rows + xorV.Rows * xorV.Cols + 1;
Console.WriteLine("  XOR parameters = " + xorParams);

long width = 4096;
long squareWeights = width * width;
long squareBiases = width;
long squareParams = squareWeights + squareBiases;
Console.WriteLine("  4096 * 4096 = " + squareWeights);
Console.WriteLine("  biases = " + squareBiases);
Console.WriteLine("  one layer parameters = " + squareParams);
Console.WriteLine("  multiplications for one input = " + squareWeights);

long layers = 64;
long stackWeights = layers * squareWeights;
long stackBiases = layers * squareBiases;
long stackParams = stackWeights + stackBiases;
Console.WriteLine("  64 * " + squareWeights + " = " + stackWeights);
Console.WriteLine("  64 * " + squareBiases + " = " + stackBiases);
Console.WriteLine("  64-layer parameters = " + stackParams);
Console.WriteLine("  multiplications for one input through 64 layers = " + stackWeights);

Console.WriteLine("Growth of a square layer, weights only");
int[] widths = [4, 16, 64, 256, 1024, 4096];
foreach (int n in widths)
{
    long count = (long)n * n;
    Console.WriteLine("  width " + n + " weights " + count);
}
