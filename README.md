# Video Game Sales Review Analysis

## Overview
This project was completed for my **Data Visualization** course. The goal of the project was to explore whether critic reviews and user reviews help explain video game sales, and whether that relationship changes across genres, platforms, and release periods.

The project combines Python-based data preparation and exploratory analysis with visual storytelling and Tableau-based visualization.

## Main Question
This project asks:

**Do critic and user reviews predict video game sales, and does that vary by genre, platform, or era?**

## Dataset
The project uses a video game sales dataset covering releases from **1980 to 2017**.

The cleaned dataset includes:
- **17,407 games**
- **12 genres**
- **31 platforms**

The data includes variables such as:
- game title
- platform
- genre
- publisher
- release year
- critic score
- critic count
- user score
- user count
- regional sales
- global sales

## Project Goals
The main goals of the project were to:
- clean and prepare the video game sales data
- explore overall relationships between reviews and sales
- compare those relationships across genres
- examine trends across platforms and release periods
- communicate findings through clear visualizations and a final Tableau project

## Methods
In this project, I:
- cleaned and standardized the dataset
- converted key fields to numeric values
- removed missing and duplicate records where needed
- created summary datasets for Tableau
- used Python for exploratory analysis and chart creation
- built visualizations to highlight important patterns in the data
- created a Tableau workbook to present the final results

## Visualizations and Analysis
The project includes visual analysis of:
- the overall relationship between critic scores and global sales
- the relationship between user scores and global sales
- differences in review-sales relationships by genre
- regional and platform-based sales summaries
- time-based patterns in releases and sales

## Key Findings
Some of the main findings from the project include:
- There is a **positive but modest** relationship between critic scores and sales.
- The overall correlation between **critic score and sales** is **0.25**.
- The overall correlation between **user score and sales** is **0.09**.
- The relationship between reviews and sales is stronger in some genres than others.
- **Role-Playing** games showed the strongest critic score to sales relationship (**0.41**).
- **Fighting** games showed the strongest user score to sales relationship (**0.25**).

These results suggest that critic reviews may be somewhat useful for understanding sales performance, but the relationship is not equally strong across all categories of games.

## Tools Used
- Python
- Jupyter Notebook
- pandas
- numpy
- matplotlib
- Tableau

## Files in This Repository
- `mainproject.ipynb` — main notebook with project analysis and visualizations
- `prepare_video_games_tableau_data.py` — script for cleaning and reshaping data for Tableau
- `Video_Game_Sales_as_of_Jan_2017.csv` — dataset used in the project
- `JHILLIARD_FINALPROJECT.twb` — Tableau workbook
- `JHILLIARD_FinalProject_Report.pdf` — final written report
- `Critic vs. Sales.png` — chart image
- `Genre Review Comparison.png` — chart image
- `Sales Over Time.png` — chart image
- `User vs Sales.png` — chart image
- `output/` — cleaned and summarized data files used for the project

## What I Learned
This project helped me practice:
- data cleaning and preparation
- visual storytelling
- comparing relationships across categories
- using Tableau to present data insights
- connecting Python analysis with dashboard design

Overall, this project helped me improve both my technical data skills and my ability to communicate findings visually.

## Author
**Justen Hilliard**  
Data Visualization Project
