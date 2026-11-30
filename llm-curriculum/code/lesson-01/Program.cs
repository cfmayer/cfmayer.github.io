// Lesson 1. Variables, int, double, multiplication, and addition.
// Run from this folder: dotnet run

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

Console.WriteLine("Whole numbers (int)");
int bags = 4;
int applesPerBag = 3;
int fromBags = bags * applesPerBag;
int extra = 2;
int total = fromBags + extra;
Console.WriteLine("  bags = " + bags);
Console.WriteLine("  apples in each bag = " + applesPerBag);
Console.WriteLine("  " + bags + " * " + applesPerBag + " = " + fromBags);
Console.WriteLine("  extra apples = " + extra);
Console.WriteLine("  " + fromBags + " + " + extra + " = " + total);

Console.WriteLine("Decimal numbers (double)");
double price = 1.5;
double count = 4;
double cost = price * count;
double tax = 0.5;
double bill = cost + tax;
Console.WriteLine("  price = " + price);
Console.WriteLine("  count = " + count);
Console.WriteLine("  " + price + " * " + count + " = " + cost);
Console.WriteLine("  tax = " + tax);
Console.WriteLine("  " + cost + " + " + tax + " = " + bill);

Console.WriteLine("Integer division drops the fraction");
int whole = 1 / 2;
double fraction = 1.0 / 2.0;
Console.WriteLine("  1 / 2 as int = " + whole);
Console.WriteLine("  1.0 / 2.0 as double = " + fraction);

Console.WriteLine("A neuron's arithmetic, preview");
double input1 = 2;
double weight1 = 3;
double input2 = 4;
double weight2 = 0.5;
double bias = 1;
double product1 = input1 * weight1;
double product2 = input2 * weight2;
double productSum = product1 + product2;
double weightedSum = productSum + bias;
Console.WriteLine("  " + input1 + " * " + weight1 + " = " + product1);
Console.WriteLine("  " + input2 + " * " + weight2 + " = " + product2);
Console.WriteLine("  " + product1 + " + " + product2 + " = " + productSum);
Console.WriteLine("  " + productSum + " + bias " + bias + " = " + weightedSum);
