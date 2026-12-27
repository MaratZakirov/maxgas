# Статья «Вывод уточнённых барометрических формул»

Исходники перенесены из Typst Web App (проект `maxwell_ext`).

## Состав

- `main.typ` — основной файл статьи (Typst).
- `listoflit.bib` — библиография.
- `fonts/` — шрифты Times New Roman (Regular, Italic, Bold, Bold Italic).
- `main.pdf` — собранная версия статьи.

## Сборка

Нужен установленный [Typst CLI](https://github.com/typst/typst/releases) (проверено на версии 0.15.1).

```sh
cd article
typst compile --root . --font-path fonts main.typ main.pdf
```

Или через скрипт:

```sh
./article/build.sh
```

При первой сборке Typst скачает пакеты `@preview/plotsy-3d`, `@preview/lilaq` и их зависимости из Typst Universe — нужен доступ в интернет.

## Открытие в PyCharm

Папка `article/` лежит внутри проекта `maxgas`, поэтому она видна в дереве проекта PyCharm.
Для редактирования `.typ` можно установить плагин Typst (Marketplace) или открыть `main.typ` как обычный текст.
Готовый `main.pdf` можно открыть прямо в PyCharm (двойной клик по файлу).
