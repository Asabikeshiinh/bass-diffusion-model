package main

import (
	"fmt"

	"bass-diffusion-model/solution"
)

// Данные: T - время (период), N - продажи
var ExampleSalesData = []struct {
	T, N int
}{
	{1, 80}, {2, 230}, {3, 610}, {4, 1420}, {5, 2870},
	{6, 5120}, {7, 8430}, {8, 12840}, {9, 18090}, {10, 23670},
	{11, 28530}, {12, 31380}, {13, 31080}, {14, 27430}, {15, 21180},
}

func main() {
	fmt.Println()
	exactN := solution.ExactBassModelSolution(24, 3, 16000, 0, 0.1, 0.41)
	calcN := solution.BassModelUpgradeEulerMethod(24, 3, 16000, 0, 0.1, 0.41)
	solution.SolutionsCompare(exactN, calcN, "plots/solutions_compare.png")
	fmt.Println("*-> График сохранен в plots/solutions_compare.png\n\n")

	p, q, m, err := solution.BassModelLeastSquaresMethod(ExampleSalesData)
	if err != nil {
		fmt.Println("*-> Ошибка оптимизации: %v\n\n", err)
		return
	}
	fmt.Printf("*-> Параметры, оценненные методом наименьших квадратов: p=%.6f, q=%.6f, m=%.2f\n\n", p, q, m)

	solution.ForecastAndPlot(ExampleSalesData)
}