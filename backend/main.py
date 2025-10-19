from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity
import torch


app = FastAPI(title="Product Recommendation API (Local Search)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


df = pd.read_csv("./notebooks//intern_data_ikarus.csv")
df = df.replace([np.nan, np.inf, -np.inf], None)
df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)


print("🔹 Generating embeddings for all products...")
df['embedding'] = df['title'].astype(str).apply(lambda x: embedding_model.encode(x))


text_gen = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=0 if torch.cuda.is_available() else -1,
    max_new_tokens=80,
    temperature=0.7
)



class ChatRequest(BaseModel):
    message: str
    conversation_history: Optional[List[dict]] = []

class ProductResponse(BaseModel):
    uniq_id: str
    title: str
    brand: str
    price: float
    category: str
    image_url: str
    generated_description: str
    similarity_score: float

class ChatResponse(BaseModel):
    message: str
    products: List[ProductResponse]

class AnalyticsResponse(BaseModel):
    total_products: int
    categories: dict
    price_stats: dict
    brand_distribution: dict
    color_distribution: dict



def generate_description(product_row):
    """Generate creative product description"""
    prompt = f"""
    Write a short and creative product description for:
    Product: {product_row['title']}
    Category: {product_row.get('categories', 'furniture')}
    Material: {product_row.get('material', 'premium material')}
    Color: {product_row.get('color', 'elegant')}.
    """
    try:
        result = text_gen(prompt)[0]['generated_text']
        return result.strip()
    except Exception:
        return product_row.get('description', 'No description available.')

def semantic_search_local(query: str, top_k: int = 5):
    """Local semantic search using cosine similarity"""
    query_vec = embedding_model.encode([query])
    embeddings = np.vstack(df['embedding'].values)
    similarities = cosine_similarity(query_vec, embeddings)[0]
    df_copy = df.copy()
    df_copy['similarity_score'] = similarities
    return df_copy.sort_values('similarity_score', ascending=False).head(top_k)



@app.get("/")
async def root():
    return {"message": "Product Recommendation API (Local Search) is running 🚀"}

@app.post("/api/chat", response_model=ChatResponse)
async def chat_recommendation(request: ChatRequest):
    """Semantic product recommendations"""
    try:
        query = request.message
        recommended = semantic_search_local(query, top_k=5)

        if recommended.empty:
            return ChatResponse(
                message="No matching products found. Please refine your query.",
                products=[]
            )

        products = []
        for _, product in recommended.iterrows():
            desc = generate_description(product)
            products.append(ProductResponse(
                uniq_id=str(product.get('uniq_id', 'N/A')),
                title=product['title'],
                brand=str(product.get('brand', 'Unknown')),
                price=float(product['price']),
                category=str(product.get('categories', 'N/A')),
                image_url=str(product.get('images', '')),
                generated_description=desc,
                similarity_score=float(product['similarity_score'])
            ))

        return ChatResponse(
            message=f"Here are {len(products)} matching products:",
            products=products
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics", response_model=AnalyticsResponse)
async def get_analytics():
    """Basic dataset analytics"""
    try:
        analytics = AnalyticsResponse(
            total_products=len(df),
            categories=df['categories'].value_counts().head(10).to_dict(),
            price_stats={
                'mean': float(df['price'].mean()),
                'median': float(df['price'].median()),
                'min': float(df['price'].min()),
                'max': float(df['price'].max()),
                'std': float(df['price'].std())
            },
            brand_distribution=df['brand'].value_counts().head(10).to_dict(),
            color_distribution=df['color'].value_counts().head(10).to_dict() if 'color' in df.columns else {}
        )
        return analytics
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/products")
async def get_all_products(skip: int = 0, limit: int = 100):
    """Paginated product list (excluding embeddings and NaN-safe)"""
    data = df.drop(columns=['embedding'], errors='ignore').copy()

    # Replace NaN and Infinity values for JSON compliance
    data = data.replace([np.nan, np.inf, -np.inf], None)

    products = data.iloc[skip:skip + limit].to_dict('records')
    return {
        "total": len(data),
        "products": products
    }


@app.get("/api/product/{product_id}")
async def get_product(product_id: str):
    """Get product details (NaN-safe)"""
    data = df.drop(columns=['embedding'], errors='ignore').copy()
    data = data.replace([np.nan, np.inf, -np.inf], None)

    product = data[data['uniq_id'] == product_id]
    if product.empty:
        raise HTTPException(status_code=404, detail="Product not found")

    return product.iloc[0].to_dict()




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
