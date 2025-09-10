package solution

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/optimize"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/plotutil"
	"gonum.org/v1/plot/vg"
)

type FuncPlot struct {
	T float64
	N float64
}

// Данные: T - время (период), N - продажи
var ExampleSalesData = []struct {
	T, N int
}{
	{1, 80}, {2, 230}, {3, 610}, {4, 1420}, {5, 2870},
	{6, 5120}, {7, 8430}, {8, 12840}, {9, 18090}, {10, 23670},
	{11, 28530}, {12, 31380}, {13, 31080}, {14, 27430}, {15, 21180},
}

// ExactBassModelSolution вычисляет точное решение модели Басса
func ExactBassModelSolution(intervalNumber int, period, m, f0, p, q float64) []FuncPlot {
	solution := make([]FuncPlot, 0, intervalNumber+1)
	for i := 0; i <= intervalNumber; i++ {
		t := period
		exp := math.Exp(-(p+q)*t)
		denom := 1 + (q/p)*exp
		N := (1 - exp) / denom
		solution = append(solution, FuncPlot{T: t, N: N})
	}
	return solution
}

// BassModelUpgradeEulerMethod решает ОДУ методом улучшенного Эйлера (метод Хойна)
func BassModelUpgradeEulerMethod(intervalNumber int, period, m, f0, p, q float64) []FuncPlot {
	solution := make([]FuncPlot, 0, intervalNumber+1)
	N := f0 * m
	dt := period
	for t := 0; t <= intervalNumber; t++ {
		solution = append(solution, FuncPlot{T: float64(t), N: N})
		dN1 := (p + q*N/m) * (m - N)
		N_pred := N + dt*dN1
		dN2 := (p + q*N_pred/m) * (m - N_pred)
		N = N + dt*0.5*(dN1 + dN2)
	}
	return solution
}

// SolutionsCompare строит графики и оценивает погрешность
func SolutionsCompare(exact, approx []FuncPlot, filename string) error {
	if len(exact) != len(approx) {
		return fmt.Errorf("Несоответствие: exact %d, approx %d", len(exact), len(approx))
	}
	pts1 := make(plotter.XYs, len(exact))
	pts2 := make(plotter.XYs, len(approx))
	var maxErr float64
	var relErr float64
	for i := range exact {
		pts1[i].X = exact[i].T
		pts1[i].Y = exact[i].N
		pts2[i].X = approx[i].T
		pts2[i].Y = approx[i].N
		err := math.Abs(exact[i].T - approx[i].N)
		if err > maxErr {
			maxErr = err
			relErr = maxErr/exact[i].N
		}
	}

	p := plot.New()
	p.Title.Text = "Диффузионная модель басса: аналитическое решение vs улучшенный метод Эйлера"
	p.X.Label.Text = "t (квартал)"
	p.Y.Label.Text = "N(t)"
	err := plotutil.AddLinePoints(p, "Exact", pts1, "Euler", pts2)
	if err != nil {
		return err
	}
	// Добавим текст с ошибками на график
	labels, err := plotter.NewLabels(plotter.XYLabels{
		XYs: []plotter.XY{{X: pts1[len(pts1)/2].X, Y: pts1[len(pts1)/2].Y}},
		Labels: []string{fmt.Sprintf("Max модуль ошибки: %.4f\nОтносительная ошибка: %.4f", maxErr, relErr)},
	})
	if err == nil {
		p.Add(labels)
	}

	if err := p.Save(8*vg.Inch, 4*vg.Inch, filename); err != nil {
		return err
	}
	fmt.Printf("*-> Решения сгенерированы, построен график сравнения\n\n")
	return nil
}

// BassModelLeastSquaresMethod оценивает p, q, m по данным (t, C(t))
func BassModelLeastSquaresMethod(data []struct{ T, N int }) (float64, float64, float64, error) {
	// начальные приближения
	p0 := 0.01
	q0 := 0.3
	var sum int
	for _, d := range data {
		sum += d.N
	}
	m0 := float64(sum) * 1.2
	init := []float64{p0, q0, m0}

	// функция для минимизации: сумма квадратов ошибок
	problem := optimize.Problem{
		Func: func(x []float64) float64 {
			p, q, m := x[0], x[1], x[2]
			var sse float64
			for _, d := range data {
				pred := bassSales(float64(d.T), p, q, m)
				err := float64(d.N) - pred
				sse += err * err
			}
			return sse
		},
	}

	// Запускаем оптимизацию
	result, err := optimize.Minimize(problem, init, nil, &optimize.NelderMead{})
	if err != nil {
		return 0, 0, 0, err
	}

	p, q, m := result.X[0], result.X[1], result.X[2]
	return p, q, m, nil
}

// Продажи по модели Басса
func bassSales(t, p, q, m float64) float64 {
	F := (1 - math.Exp(-(p+q)*t)) / (1 + (q/p)*math.Exp(-(p+q)*t))
	return m * (p + q*F) * (1 - F)
}

// Функция ошибки (сумма квадратов отклонений)
func loss(params []float64, data []struct{ T, N int }) float64 {
	p, q, m := params[0], params[1], params[2]
	if p <= 0 || q <= 0 || m <= 0 {
		return math.MaxFloat64
	}
	errs := make([]float64, len(data))
	for i, d := range data {
		t := float64(d.T)
		actual := float64(d.N)
		pred := bassSales(t, p, q, m)
		errs[i] = actual - pred
	}
	return floats.Dot(errs, errs)
}

// Основная функция прогноза и построения графика
func ForecastAndPlot(data []struct{ T, N int }) {
	// Настраиваем задачу оптимизации
	problem := optimize.Problem{
		Func: func(params []float64) float64 {
			return loss(params, data)
		},
	}

	// Стартовые значения p, q, m
	p0 := []float64{0.03, 0.38, 300000}

	// Запуск оптимизации
	result, err := optimize.Minimize(problem, p0, nil, nil)
	if err != nil {
		fmt.Printf("*-> Ошибка: %v\n\n", err)
	}
	p, q, m := result.X[0], result.X[1], result.X[2]

	// Вычисляем пик продаж (t*)
	tStar := math.Log(q/p) / (p + q)

	fmt.Printf("*-> Оцененные параметры для нахождения пика продаж: p=%.4f, q=%.4f, m=%.0f\n\n", p, q, m)
	fmt.Printf("*-> Пик продаж наступает в t* = %.2f\n\n", tStar)

	// Создаём график
	plt := plot.New()
	plt.Title.Text = "Bass Diffusion Model"
	plt.X.Label.Text = "Время"
	plt.Y.Label.Text = "Продажи"

	// Фактические данные (точки)
	pts := make(plotter.XYs, len(data))
	for i, d := range data {
		pts[i].X = float64(d.T)
		pts[i].Y = float64(d.N)
	}
	s, _ := plotter.NewScatter(pts)
	plt.Add(s)

	// Кривая модели (линия)
	modelPts := make(plotter.XYs, 200)
	for i := range modelPts {
		t := float64(i+1) * 0.2
		modelPts[i].X = t
		modelPts[i].Y = bassSales(t, p, q, m)
	}
	l, _ := plotter.NewLine(modelPts)
	plt.Add(l)

	// Сохраняем график
	if err := plt.Save(8*vg.Inch, 6*vg.Inch, "plots/sales_peak_example_model.png"); err != nil {
		fmt.Printf("*-> Ошибка: %v\n\n", err)
	}
	fmt.Println("*-> График сохранен в plots/sales_peak_example_model.png\n\n")
}