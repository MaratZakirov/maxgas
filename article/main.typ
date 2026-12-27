// Документ: Вывод уточненных барометрических формул

#set par(justify: true)

#import "@preview/plotsy-3d:0.2.1": plot-3d-surface
#import "@preview/lilaq:0.5.0" as lq
#show heading.where(level: 1): set block(above: 1em, below: 0.5em)
#set math.equation(
  numbering: "(1)",
  supplement: none,
)

#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(
      el.numbering,
      ..counter(math.equation).at(el.location())
    ))
  } else {
    it
  }
}

#let today = datetime.today()

// Формат страницы и поля (аналог geometry)
#set page(
  paper: "a4",
  margin: (
    top: 2cm,
    bottom: 2cm,
    left: 3cm,
    right: 1.5cm,
  ),
)

#set heading(numbering: "1.1")

// Базовые настройки шрифта и языка
#set text(
  font: "Times New Roman",
  size: 12pt,
  lang: "ru"
)

#set par(
  leading: 1.5em - 1em, // Создает чистый полуторный интервал
  first-line-indent: 1.25cm, // Абзацный отступ
  justify: true,        // Выравнивание по ширине
)

// Чтобы первый абзац после заголовка ТОЖЕ имел отступ:
#show heading: it => it + par(text(size: 0pt, "")) 

// Заголовок и автор
#show heading.where(level: 1): set block(above: 1em, below: 0.5em)

#align(left)[
  Код специальности ВАК: 1.3.8 \ УДК: 551.510.42
]

#align(right)[
  #v(1em)
  *Закиров Марат Энварович*
  #v(0.25em)
  инженер программист нейронных сетей

  #v(0.25em)
  ООО «Камера БиАй», г. Москва, ул. Мантулинская, д. 24
  
  E-mail: mzakirov1952\@.gmail.com

  #v(0.25em)
]

#align(center)[
  #text(size: 1.4em, weight: "bold")[Вывод уточненных барометрических формул]

  // Небольшой вертикальный отступ
  #v(0.75em)
]

#v(1.5em)


// 1. Заголовок аннотации
#align(center)[
  #text(size: 1.4em, weight: "bold")[Аннотация]
]

// 2. Блок текста аннотации
#block(inset: (x: 1cm))[ 
  #set text(size: 10pt) 
  #set par(first-line-indent: 0pt, justify: true, leading: 0.6em)
  
  В настоящей работе рассматривается уточнение барометрической формулы Больцмана,
  с учётом вариаций температуры, вызванных адиабатическим градиентом.
  Классическая барометрическая формула Больцмана, широко представляемая в учебниках,
  является недостаточно обоснованной, так как игнорирует важный физический факт
  непостоянства температуры в разных слоях газового столба. Предлагаемая формула,
  получаемая путем интегрирования в элементарных функциях достаточно простого
  дифференциального уравнения, известна специалистам в области атмосферной физики
  и лучше согласуется с наблюдениями. Что открывает перспективы для включения
  этих уточнений в учебные материалы как стандарт вместо Больцмановской формулы.
  Кроме того этот подход дает несколько иную интерпретацию Максвелловских статистик
  для распределения частиц, в которую теперь имеет смысл включить и высоту,
  или потенциальную энергию частицы.
  
  // 3. Ключевые слова (сразу под текстом)
  #v(1em)
  *Ключевые слова:* барометрическая формула, атмосфера, температурный градиент
]

// 1. Заголовок аннотации
#align(center)[
  #text(size: 1.4em, weight: "bold")[Abstract]
]

// 2. Блок текста аннотации
#block(inset: (x: 1cm))[ 
  #set text(size: 10pt) 
  #set par(first-line-indent: 0pt, justify: true, leading: 0.6em)
  
  This paper considers a refinement of the Boltzmann barometric formula that takes into account temperature variations caused by the adiabatic lapse rate.
  The classical Boltzmann barometric formula, widely presented in textbooks, is insufficiently justified because it ignores the important physical fact that temperature is not constant in different layers of a gas column.
  The proposed formula, obtained by integrating in elementary functions a fairly simple differential equation, is known to specialists in atmospheric physics and agrees better with observations.
  This opens up prospects for introducing these refinements into teaching materials as a standard in place of the Boltzmann formula.
  In addition, this approach provides a somewhat different interpretation of Maxwellian statistics for particle distributions, in which it now makes sense to include height, or the potential energy of a particle.
  
  // 3. Ключевые слова (сразу под текстом)
  #v(1em)
  *Keywords*: barometric formula, atmosphere, temperature gradient
]

#v(2em) // Отступ перед началом основного текста

// Основной текст
= Введение

В 1861 году Людвиг Больцман предложил формулу для определения зависимости
концентрации молекул газа от высоты в гравитационном поле, исходя из предположения
о постоянстве температуры по высоте. Однако это условие в реальных атмосферных
условиях оказалось невыполнимым. Авторы @feynman1972 идут
на уловки в попытке обосновать Больцмановскую формулу, тем самым как бы снимая
вопрос градиента температур который широко известен в среде специалистов занимающихся атмосферой @atm_lapse_idc. Современные уточнённые версии барометрической формулы
@ussa1976, учитывающие температурные градиенты, обеспечивают более точное
согласие с эмпирическими данными и не требуют предположения изотермичности
атмосферы. Атмосфера, как сложная многослойная термодинамическая система, в
нижних её слоях (до 10 км), где сосредоточено около 80%, хорошо описывается
понятием сухого адиабатического градиента, что наглядно объясняет линейное
снижение температуры с высотой и, соответственно, даёт обоснование формуле
распределения концентрации молекул по высоте.

= Вывод адиабатического градиента
\
Вывести адиабатический градиент температуры можно несколькими путями. Адиабатическим он называется потому что рассматривается как бы изолированный газовый столб атмосферы. К сожалению вывод разными способами не получается одну и ту же формулу, и пока не ясно почему и какая из них правильнее. Но мы укажем ту из них которая с нашей точки зрения лучше согласуется с наблюдаемыми данными.

== Через сохранение энергии
\
Рассмотрим ситуацию когда все частицы газа заперты в  изолированной ёмкости, находящейся внутри другой изолированной ёмкости высотой в несколько километров. Как только внутренняя изолированная ёмкость повреждается из нее истечет газ, который попадет во внешнюю изолированную ёмкость большого объёма. Итак получим формулу, где левая часть соответствует ситуации до расширения, а правая после адиабатического расширения (без совершения работы).

#math.equation(block: true)[$nu k T_0 = m g h + nu k T(h)$]<eq-1>

Домножим на число Авогадро, переупорядочим и получим следующее выражение

#math.equation(block: true)[$T(h)=T_0-(M g)/(nu R)h$]<eq-2>

Находим искомый градиент @Lente2020BarometricFV

$ alpha = (M g)/(nu R) $

Путем простого расчета получим его значение для атмосферы земли, подставив туда молярную массу воздуха равную приблизительно $0.029 "kg"/"mol"$ (что мало отличается от доминирующего в атмосфере азота) $(M_"воздух" g)/(nu R)=(0.029"kg"/"mol" dot 9.81 m/s^2)/(5 dot 8.31 J/("mol" * K))=6.8 K/"km"$ что достаточно близко к наблюдаемому значению $6.5K/"km"$

Эта формулировка взята из @Lente2020BarometricFV но расчет представленный там неверен.

== Через гидростатическое равновесие
\
Формула гидростатического равновесия @tatum2026, не зависит от того едина температура или нет. Давление падает с высотой на вес молекул газа.  Более формально, имеем колонну высотой $dif h$ и шириной основания $A$ в которой действует плотность частиц $rho(h)$. Масса данной колонны определена, вообще говоря интегралом
$integral_h^(h+d h)A rho(t) dif t$ данный интеграл чисто интуитивно (если строго то по теореме о средних интеграла) преобразуется.

$integral_h^(h+dif h)A rho(t)dif t = A rho(xi)dif h$ где $xi in [h,h+dif h]$. При $dif h -> 0, xi -> 0$ получаем $A rho(xi)dif h -> rho(h)$


На высоте $h+dif h$ давление будет чуть меньше, так как не нужно больше поддерживать массу $A rho(h)dif h$ Таким образом разница давления будет  

#math.equation(block: true)[$dif p=(g rho(h)A dif h)/A=g rho(h)dif h$]<eq-hydrostatic-equlibrium>

Эта формула верна в равновесном случае, нет токов вещества или его макро-параметров. Пока мы ничего не сказали о том какова функция давления $p(h, T(h))$

Концентрация может быть связана с давлением по закону идеального газа $p V=n R T$

Таким образом

$ p(h)=n/V R T=m/(M V) R T= rho(h) R T(h)/M $<eq-ideal-gas>

Выражаем плотность через давление и температуру $ rho(h)=(M p(h))/(R T(h))$


Вставляем в формулу с давлением и получаем

$ dif p=g rho(h)dif h=(g M p(h))/(R T(h))dif h $

Или

$  (dif p)/(dif h)=(M g)/(R T(h))p(h) $<eq-dp-dh>

Из закона идеального газа

#math.equation(block:true)[$(p V)/T=(p_0 V_0)/T_0$]<ideal_gas_law1>

Из закона адиабатического расширения $p V^gamma=p_0 V_0^gamma$ следует

#math.equation(block:true)[$V=V_0 (p_0/p)^(1/gamma)$]<adiab_volume1>

Далее из @ideal_gas_law1 и @adiab_volume1

#math.equation(block: true)[$T=T_0 (p_0/p)^(1/gamma-1)$]<pressure_adiab>

Найдем производную @pressure_adiab по высоте $h$ заметив что производная содержит себе саму функцию $T(h)$

#math.equation(block: true)[$(dif T(h))/(dif h)=T_0p_0^(1/gamma-1)(1-1/gamma)p(h)^(-1/gamma)(dif p(h))/(dif h)=T_0 (p_0/p(h))^(1-1/gamma)(1-1/gamma)/(p(h))(dif p)/(dif h)=(1-1/gamma)T(h)/p(h)(dif p)/(dif h)$]<temp_gradient1>

Подставим теперь в это выражение значения из @eq-dp-dh и $gamma=C_p/C_}=(nu+1)/nu$ и получим

#math.equation(block: true)[$(dif T(h))/(dif h)=(1-1/gamma)(T(h))/(p(h))(dif p)/(dif h)=(1-1/gamma)(T(h))/(p(h))(M g)/(R T(h))p(h)=(1-1/gamma)(M g)/R=(M g)/((nu+1)R)$]<temp_gradient2>

Подставив молярную массу воздуха, получим

$frac(M_"воздух" g, (nu + 1) R) = frac(0.029 ("kg")/("mol") dot 9.81 ("m")/("s"^2), 6 dot 8.31 ("J")/(("mol") dot K)) = 5.7 "K/km"$ что несколько хуже согласуется с экспериментальными данными.

== Через дифференциал от адиабатического процесса
\
Возьмем дифференциал от закона адиабатического расширения и повторим вывод @brune2024

#math.equation(block: true)[
  $P V^gamma = "const" => dif (P V^gamma) = 0 => dif P V^gamma + gamma P dif V (V^gamma)/V = 0 => P dif V = - (V dif P)/gamma$
]<eq-adiabatic_expansion1>

Применим первый закон термодинамики $delta Q=dif U+delta A$

Для адиабатического процесса нет притока внешней теплоты поэтому

#math.equation(block: true)[$0 = d U + delta A = m c_v d T + P d V = m c_v d T - (V d P)/gamma = 0$]<eq-first_law1>

Помним что $rho=m/V$ и $gamma=c_p/c_v$ получаем

#math.equation(block: true)[$m c_v dif T = (V dif P)/gamma => rho c_v dif T = (dif P)/gamma => dif P = rho c_p dif T$]<eq-heat>

В то же время мы уже знаем из закона гидростатического равновесия @eq-hydrostatic-equlibrium ($dif p=g rho(h)dif h$), с учетом обеих формул получается

#math.equation(block: true)[$dif p = g rho(h) dif h = rho(h) c_p d T => frac(dif T, dif h) = g/c_p$]<eq-temp-gradient>

Подставив молярную массу воздуха, получим

#math.equation(block: true)[$frac(M_"воздух" g, (nu/2 + 1) R) = frac(0.029 "kg"/"mol" dot 9.81 "m"/("s"^2), 3.5 dot 8.31 ("J")/(("mol") dot K)) = 9.7 "K/km"$]<eq-air2>, данный градиент согласуется с экспериментальными данными хуже всего.

В любом из этих трех способов вывода сухого адиабатического градиента получается линейная функция зависимости температуры в (условно изолированном, адиабатическом) газовом столбе от высоты где $alpha$ постоянный показатель градиента температуры.

#math.equation(block: true)[$T(h) = T_0 - alpha h$]<eq-true-temp>

= Вывод концентрации с учетом градиента температуры
\
Теперь нам следует поправить (вернее переписать) классическую формулу Больцмана для концентрации частиц в атмосфере с учетом явления адиабатического градиента. Оригинальная формула Больцмана была получена для константной температуры

#math.equation(block: true)[$n(h) = n_0 e^(-m g h / (k T))$]<eq-original-bolzman1>

которая выведена из формулы для давления, в предположении одинаковой температуры, которая вводит прямую пропорциональность между давлением и концентрацией (постоянны и объем и температура)

#math.equation(block: true)[$p(h) = p_0 e^(-m g h / (k T))$]<eq-original-bolzman2>

В случае же температуры как функции от высоты с этим нельзя согласится. Рассмотрим уравнение гидростатического равновесия в дифференциальной форме

#math.equation(block: true)[$frac(d p(h), d h) = - m g n(h)$]<eq-hydrostatic4>

Теперь рассмотрим основное уравнение термодинамики, связывающие давление, объем и температуру, в котором температура более не является константной, а есть функция от высоты.

#math.equation(block: true)[$p = n(h) k T(h)$]<eq-main-pvt>

Продифференцируем по высоте @eq-main-pvt и приравняем к гидростатическому уравнению @eq-hydrostatic4

#math.equation(block: true)[$frac(dif, dif h)(n(h) k T(h)) = - m g n(h)$]<eq-equality1>

Получим дифференциальное уравнение со вторым членом, который теперь уже так просто не упрощается (если бы $T$ была константной, то упростился бы и мы бы получили формулу Больцмана)

#math.equation(block: true)[$frac(dif n(h), dif h) k T(h) + n(h) k frac(dif T(h), dif h) = - m g n(h)$]<eq-equality2>

В силу @eq-true-temp

#math.equation(block: true)[$frac(d n(h), d h) k T(h) + n(h) k frac(d T(h), d h) = frac(d n(h), d h) k (T_0 - alpha h) - n(h) k alpha = - m g n(h)$]<eq-equality3>

Упростим и перенесем подобные члены и получим

#math.equation(block: true)[$frac(dif n(h), n(h)) = frac(k alpha - m g, k (T_0 - alpha h)) dif h$]<eq-dn-ratio>

Проинтегрируем

#math.equation(block: true)[
  $ln(n(h)) = integral frac(k alpha - m g, k (T_0 - alpha h)) dif h = - (1/alpha) (alpha - m g / k) integral frac(dif (T_0 - alpha h), T_0 - alpha h) = (m g /(k alpha) - 1) ln(T_0 - alpha h)$
]<eq-ln-integral>

И отсюда получаем 

#math.equation(block: true)[
  $n(h) = C_0 (C_1 (T_0 - alpha h))^((m g)/(k alpha) - 1)$
]<eq-n-height>

Теперь вспомним о граничных условиях и поймем что $n(h) = C_0(C_1T_0)^((m c_p)/k-1)$ единственный осмысленный вариант это когда $C_1=1/T_0$ так же обозначим $С_0$ как $n_0$ и получим

#math.equation(block: true)[
  $n(h) = n_0 (1 - (alpha / T_0) h)^((m g)/(k alpha) - 1)$
]<eq-n-final>

Если вспомним что $alpha=g/c_p$ это градиент температуры то можно переписать как

$n(h)=n_0(1-frac(alpha,T_0)h)^(frac(M g,alpha R)-1)$

Причем подобную формулу можно вывести и для давления и она окажется равной @tecscience_adiabatic_barometric

#math.equation(block: true)[
  $p(h) = p_0 (1 - (alpha / T_0) h)^((M g)/(alpha R))$
]<eq-p-height>

И отражает тот смысл что концентрация убывает чуть медленнее чем давление, концентрация как бы компенсирует снижающуюся линейно температуру.

Далее приведем график концентрации атмосферы (ussa1972)

Строим график

#let kilometers = (0.0, 0.9, 1.8, 2.7, 3.6, 4.5, 5.5, 6.4, 7.3, 8.2, 9.1, 10.0)
#let yy = (1,2,3,4,5,6,7,8,9,10,11,12)
#let ussa1972 = (1.23, 1.12, 1.03, 0.94, 0.85, 0.77, 0.7, 0.63, 0.57, 0.51, 0.46, 0.41)
#let bolz = (1.23, 1.1, 0.99, 0.9, 0.81, 0.73, 0.66, 0.59, 0.53, 0.48, 0.43, 0.39)
#let adiab = (1.23, 1.13, 1.03, 0.95, 0.86, 0.79, 0.72, 0.65, 0.59, 0.53, 0.48, 0.43)
#let bolz_error = (0.0, 1.6, 3.0, 4.2, 5.2, 5.9, 6.5, 6.9, 7.0, 6.9, 6.5, 5.9)
#let adiab_error = (0.0, 0.4, 0.7, 1.1, 1.5, 1.8, 2.2, 2.6, 3.0, 3.4, 3.9, 4.3)

#grid(
  columns: (1fr, 1fr),
  gutter: 1cm,

  // Content block enables label attachment
  [
    #figure(
      lq.diagram(
        title: [Плотность атмосферы],
        width: 7cm,    // Larger width
        height: 5cm,   // Larger height
        xaxis: (label: [km]),
        yaxis: (label: [$"kg"\/m^3$]),
        lq.plot(kilometers, ussa1972,
          stroke: red, label: [ussa1972]),
        lq.plot(kilometers, bolz,
          stroke: green, label: [bolz]),
        lq.plot(kilometers, adiab,
          stroke: blue, label: [adiab]),
      ),
      caption: [ ],
      supplement: [Рис],
      numbering: "1"
    ) <plot1>  // Unique label here
  ],

  [
    #figure(
      lq.diagram(
        title: [Ошибка %],
        width: 7cm,    // Larger width
        height: 5cm,   // Larger height
        xaxis: (label: [km]),
        yaxis: (label: [%]),
        lq.plot(kilometers, adiab_error,
          stroke: blue, label: [adiab]),
        lq.plot(kilometers, bolz_error,
          stroke: green, label: [bolz]),
      ),
      caption: [ ],
      supplement: [Рис],
      numbering: "1"
    ) <plot2>
  ],
)

= Распределение скоростей в зависимости от высоты
\
Рассмотрим распределение максвелла по импульсам, с учетом температурного градиента, чего классические учебники  обычно делают так по умолчанию исходят от идеи о постоянно температуре @mb_distribution_overview.

#math.equation(block: true)[
  $f(p) = 4 pi (2 pi m k T)^(-3/2) p^2 e^(- p^2 / (2 m k T))$
]<eq-maxwell_momentum>

Если учесть факт разных температур на разных высотах то можно обобщить

#math.equation(block: true)[
  $f_z(p, z) = f(p, T(z)) (n(z) / (integral_(z_0)^infinity n(z) dif z))$
]<eq-new_momentum>

Для получения общей концентрации надо не только учесть разную температуру на разных высотах, что даст корректное распределение на данной высоте, но и долю этого слоя. Посчитаем статистическую сумму плотности атмосферы по высоте, сумма получается интегрирование степенной функции $integral_(z=0)^frac(T_0, alpha)n(z)dif z$

#math.equation(block: true, numbering: "(1)")[
  $integral_0^(T_0/alpha) n_0 (1 - (alpha/T_0) z)^((M g)/(alpha R) - 1) dif z
  = - n_0 (T_0/alpha) integral_0^(T_0/alpha) (1 - (alpha/T_0) z)^((M g)/(alpha R) - 1) dif (1 - (alpha/T_0) z) =\ - n_0 (T_0/alpha) (alpha R)/(M g) [(1 - (alpha/T_0) z)^((M g)/(alpha R)) ]_(0)^(T_0/alpha) = n_0 (R T_0)/(M g)$
]<eq-integral-norm>

Соответственно функция распределения по высоте 

#math.equation(block: true)[
  $n_p(z) = (M g)/(T_0 R) (1 - (alpha / T_0) z)^((M g)/(alpha R) - 1)$
]<eq-height-prob>

Итоговая формула для распределения импульсов частиц в атмосфере (в потенциальном поле) будет выгладить так

#math.equation(block: true)[
  $f_z(p, z) = f(p, T) n_p(z) = 4 pi (2 pi m k (T_0 - alpha z))^(-3/2) p^2 e^(- p^2 / (2 m k (T_0 - alpha z))) (M g)/(T_0 R) (1 - (alpha / T_0) z)^((M g)/(alpha R) - 1)$
]<eq-fz-long>

На @plot3 изображена функция распределения по импульсу и высоте для азота. Имеется заметное смещение моды распределения для каждого слоя по высоте. Рассмотрим ссылку @Gerlich2010Barometric. Следующую ссылку @ussa1976[стр. 42]. @Lente2020BarometricFV @feynman1972

#import "@preview/plotsy-3d:0.2.1": plot-3d-surface

#let color-func(x, y, z, x-lo, x-hi, y-lo, y-hi, z-lo, z-hi) = {
  let norm-z = calc.max(0, calc.min(1, (z - z-lo) / (z-hi - z-lo)))
  let hue = 240deg * (1.0 - norm-z)  // линейно от синего к красному
  color.hsl(hue, 80%, 50%).transparentize(60%)
}

#let func(in_x, y) = {
  let L = 0.00649 // K/m
  let x = in_x * 1e-26
  let pi = calc.pi
  let r = 4.65e-26
  let k = 1.38e-23
  let T0 = 288.15
  let lapse = 0.00649
  let g = 9.81
  let M = 0.028
  let m = 4.65e-26
  let R = 8.314
  let h = y * 1000
  let p = x * 1000
  let T = T0 - lapse * h
  let term1 = 4 * pi  * (p / (2 * pi * m * k * T)) * calc.pow(2 * pi * m * k * T, -0.5)
  let term3 = calc.exp(-calc.pow(p, 2) / (2 * m * k * T))
  let term4 = (M * g) / (T0 * R)
  let term5 = calc.pow((1.0 - (L / T0) * h), ((M * g) / (L * R) - 1.0))
  return term1 * term3 * term4 * term5 * 3.3e-42
}

#align(center)[
  #figure(
    plot-3d-surface(
      func,
      rotation-matrix: ((4, 7, 20), (0, -1, 0)),
      color-func: color-func,
      subdivisions: 5,
      subdivision-mode: "increase",
      scale-dim: (0.1, 0.06, 0.15),  // равные длины X и Y
      xdomain: (0, 6),
      ydomain:  (0, 10),
      pad-high: (0,0,0), // padding around the domain with no function displayed
      pad-low: (0,0,0),
      axis-step: (1, 1, 75),
      axis-labels: ($"kg" dot m\/s dot 10^(-26)$, "km", "f(p,z)",),
      axis-label-offset: (0.2, 0.12, 0.11),  // Позиция (опционально)
      dot-thickness: 0.05em,
      front-axis-thickness: 0.1em,
      front-axis-dot-scale: (0.05,0.05),
      rear-axis-dot-scale: (0.08,0.08),
      rear-axis-text-size: 0.9em,
      axis-label-size: 1.5em,
      xyz-colors: (red,green,blue),
    ),
    caption: [ ],
    supplement: [Рис],
    numbering: "1"
  ) <plot3>
]

#pagebreak()

= Компьютерное моделирование

Составим короткую программу для получения эффекта адиабатического градиента на ЭВМ. 

== Математическая модель

Математическая модель для программы представляет из себя, движения частиц газа. $N$ частиц газа находятся в пространстве 1 на 1 на 1 условных единиц, частицы движутся по баллистической траектории, под дейсвием силы тяжести. Симуляция идет методом Реунге Кутта.

Для столкновений используется упрощенная, но выразительная и корректная модель согласно которой. Каждый такт работы системы $d t$ в пространстве разделенном равномерно на несколько секторов рассматриваются несколько случайных пар частиц. Каждый такт все частицы которые попали в этот сектор разбиваются на случайные пары и определенная доля этих пар вступает в обмен импульсами.

Одноатомный газ содержит частицы двух масс, условно ксеноео и аргон (тяжелые интерные одноатомные газы) эти газа могут выступать в качестве идеальных. Специально выбрана смесь газов так как взаимодейсвие частиц одной массы не приводит к диффузии испульса и взаимодейсвие частиц в этом случае сводится к обмену импульями, если учесь что частицы не различимы - то по сути взаимодейсвия не происхожит.

Псевдокод такойго симулятора выглядит следущим образхом





#bibliography("listoflit.bib")//, style: "gost-r-7.0.5-2008-numeric")

#pagebreak()

Сведения об авторе

- Закиров Марат Энварович
- закончил специалитет МИРЭА, аспирантуру МФТИ, ученой степени нет
- специалитетт МИРЭА
- mzakirov1952\@gmail.com
- г. Москва Голубинская 32/2 к 711 индекс 117463
- +7 916 223 64 17
- Рубрика "Етественные науки"
- 1