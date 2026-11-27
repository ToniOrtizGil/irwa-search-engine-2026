# Baseline vs improved RAG

Model: `openai/gpt-oss-20b`. Ranking: our score (Part 3). The baseline gets the top 20 (pid and title), the improved version the top 8 with their data.

## men white sneakers

66 results. Top 5: 

1. Sneakers For Men  (White) (SHOFWYGYHFTWEG6Y) - Rs 399.0 - rating 4.0 - in stock
2. Sneakers For Men  (White) (SHOFP3VY2JWXSPD4) - Rs 474.0 - rating 3.8 - in stock
3. Men Solid Peds/Footie/No-Show  (Pack of 3) (SOCFJNAX3CA3B5NA) - Rs 249.0 - rating 4.7 - in stock
4. Printed, Striped Men Round Neck Dark Blue, White, Maroon T-Shirt (TSHFWWUJYRVU3B5J) - Rs 426.0 - rating 4.5 - in stock
5. Printed, Striped Men Round Neck Dark Blue, White, Orange T-Shirt (TSHFWWUJZ7SFGVSX) - Rs 426.0 - rating 4.5 - in stock

**Baseline** (0.9 s)

```
- Best Product: SHOFWYGYHFTWEG6Y Sneakers For Men  (White)  
- Why: This item is a direct match for “men white sneakers,” offering the exact style and color the user asked for.  
- Alternative: SHOFP3VY2JWXSPD4 Sneakers For Men  (White)
```

**Improved** (0.4 s)

```
Best match: Sneakers For Men  (White) (PID SHOFWYGYHFTWEG6Y)  
Why: It is a white men’s sneaker, in stock, has the highest rating (4.0/5) and the lowest price (Rs 399).  
Also consider: Sneakers For Men  (White) (PID SHOFP3VY2JWXSPD4) – same type, slightly higher price and rating.
```

## women v neck tshirt

269 results. Top 5: 

1. Solid Women V-neck Blue T-Shirt (TSHF2DZ7WYBTNGUA) - Rs 274.0 - rating 4.3 - in stock
2. Self Design Women V Neck Grey T-Shirt (TSHFT3NCRZGH8QZ2) - Rs 249.0 - rating 4.6 - in stock
3. Solid Women V-Neck Green T-Shirt (TSHFACN2PUTTYFE9) - Rs 299.0 - rating 4.6 - in stock
4. Solid Women V-Neck Yellow T-Shirt (TSHFACN2YXEZ93GW) - Rs 299.0 - rating 4.6 - in stock
5. Solid Women V-neck Red T-Shirt (TSHF2DZ75EQPNS7Y) - Rs 274.0 - rating 4.1 - in stock

**Baseline** (0.7 s)

```
- Best Product: TSHF2DZ66KGHGW7W Solid Women V-neck White T-Shirt  
- Why: The solid white color is the most versatile choice, fitting casual or semi‑formal settings easily. It features the classic V‑neck style that is flattering for a wide range of body types and is a wardrobe staple.  
- Alternative (optional): TSHF2DZ7WYBTNGUA Solid Women V-neck Blue T-Shirt – another solid color option that offers a pop of color while keeping the same flattering V‑neck design.
```

**Improved** (13.9 s)

```
Best match: Solid Women V-Neck Green T-Shirt (PID TSHFACN2PUTTYFE9)  
Why: In stock, V‑neck, solid pattern, cotton blend, slim fit, 4.6/5 rating, Rs 299 (70% off).  

Also consider: Solid Women V-Neck Yellow T-Shirt (PID TSHFACN2YXEZ93GW) – same specs, same price.
```

## cheap women kurta with good rating

189 results. Top 5: 

1. Women Solid Cotton Blend Straight Kurta  (Black) (KTAFZFX7HTMGQCG6) - Rs 390.0 - rating 5.0 - in stock
2. Women Solid Cotton Blend Straight Kurta  (Red) (KTAFZFX7MGG3ZTYP) - Rs 390.0 - rating 5.0 - in stock
3. Women Solid Cotton Blend Straight Kurta  (Light Blue) (KTAFZFX7Y5UJGF8Y) - Rs 390.0 - rating 5.0 - in stock
4. Women Solid Pure Cotton Straight Kurta  (Orange) (KTAFZTBNTJSU5KVN) - Rs 390.0 - rating 4.1 - in stock
5. Women Solid Pure Cotton Straight Kurta  (Light Blue) (KTAFZTBN5BH6EWHQ) - Rs 390.0 - rating 4.1 - in stock

**Baseline** (4.8 s)

```
- Best Product: KTAFWPYJHZMT9WPK Women Solid Cotton Blend Straight Kurta (White)  
- Why: This is a basic, all‑cotton blend kurta that tends to be inexpensive and widely available. The white color is a staple choice, often receiving solid customer approval for its fit, comfort, and versatility, making it a reliable, budget‑friendly option.  
- Alternative: KTAFZFX7HTMGQCG6 Women Solid Cotton Blend Straight Kurta (Black)
```

**Improved** (14.7 s)

```
Best match: Women Solid Cotton Blend Straight Kurta  (Black) (PID KTAFZFX7HTMGQCG6)  
Why: 5.0/5 rating, lowest price Rs 390, in stock, matches all requested attributes.  

Also consider: Women Solid Cotton Blend Straight Kurta  (Red) (PID KTAFZFX7MGG3ZTYP) – same price and rating.
```

## men leather sneakers red cotton

1 results. Top 5: 

1. Sneakers For Men  (Blue, Red) (SHOFTVUBUUHCRZGS) - Rs 474.0 - rating 4.4 - in stock

**Baseline** (4.4 s)

```
There are no good products that fit the request based on the retrieved results.
```

**Improved** (5.3 s)

```
No good match found. The only returned item (Shoes for Men – Blue, Red) is made of canvas, not leather or cotton.
```

## women printed kurta under 500

7 results. Top 5: 

1. Women Printed Cotton Blend Straight Kurta  (Blue) (KTAFD2U96GQBXCSP) - Rs 499.0 - rating 4.0 - in stock
2. Women Printed Cotton Blend Straight Kurta  (Beige) (KTAFD2U9CPNYSPX7) - Rs 499.0 - rating 4.0 - in stock
3. Women Printed Cotton Blend Straight Kurta  (Beige) (KTAFD2U9H96RNW3H) - Rs 499.0 - rating 4.0 - in stock
4. Women Printed Cotton Blend Straight Kurta  (Blue) (KTAFD2U9TD6VNWFY) - Rs 499.0 - rating 4.0 - in stock
5. Women Printed Cotton Blend Straight Kurta  (Blue) (KTAFD2U9YFW3CFPR) - Rs 499.0 - rating 4.0 - in stock

**Baseline** (4.5 s)

```
There are no good products that fit the request based on the retrieved results.
```

**Improved** (14.8 s)

```
Best match: Women Printed Cotton Blend Straight Kurta  (Blue) (PID KTAFD2U96GQBXCSP)  
Why: 4.0/5 rating, Rs 499, 75% off, in stock, matches all requested attributes (women, printed, under 500).  

Also consider: Women Printed Cotton Blend Straight Kurta  (Beige) (PID KTAFD2U9CPNYSPX7) – same price and rating.
```

## iphone charger

0 results. Top 5: 


**Baseline** (2.5 s)

```
There are no good products that fit the request based on the retrieved results.
```

**Improved** (0.0 s)

```
There are no products in the catalogue that match this search. Try fewer or more general words.
```
