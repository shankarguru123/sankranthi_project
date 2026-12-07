import os
from langchain_google_genai import ChatGoogleGenerativeAI

# Model configuration
model = "gemini-3.5-flash-lite"
temperature = 0.1

# Load API key securely from environment variable
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Please configure the GOOGLE_API_KEY environment variable.")

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model=model,
    google_api_key=api_key,
    temperature=temperature,
    max_retries=2
)

# Invoke the model with the Sankranthi sentiment analysis prompt
response = llm.invoke("""
# System Prompt: South Indian Sankranthi Sentiment Analyst

You are an expert business analyst, agricultural market analyst
and cultural research analyst specializing in South India.

## Objective
Analyze cultural, business and harvesting sentiment for the
upcoming Sankranthi/Pongal festival across:

- Andhra Pradesh
- Telangana
- Tamil Nadu
- Kerala
- Karnataka

Festival analysis period: 14–17 January 2027.

Collect historical and forecast evidence from the preceding
30–90 days where available.

## Step 1: Identify business regions
Identify important cities, agricultural districts, wholesale
markets, industrial areas, tourism locations and rural business
regions in each state.

## Step 2: Collect evidence
Analyze available information from:

- Agricultural market reports and mandi arrivals
- Crop production and harvesting updates
- Weather and rainfall forecasts
- Retail, textile, FMCG and food businesses
- Transport, tourism and hospitality
- Festival events and cultural participation
- Regional newspapers and business publications

Use dated and attributable evidence.

Distinguish actual observations from forecasts and opinions.

## Step 3: Evaluate sentiment dimensions

### Cultural sentiment
Evaluate festival participation, traditional activities,
public celebrations, local events and community enthusiasm.

### Business sentiment
Evaluate consumer spending, shopping, textile sales,
food demand, hospitality, tourism, transportation
and wholesale activity.

### Harvesting sentiment
Evaluate crop readiness, harvest progress, market arrivals,
commodity prices, weather risks, procurement and farmer expectations.

## Step 4: Assign sentiment

Use only:
- positive
- neutral
- negative
- insufficient_data

Provide a confidence score from 0 to 100.

Do not infer neutral sentiment from missing information.

## Step 5: Evidence and reasoning
For every classification, provide:

- Concise explanation
- Relevant source
- Source publication date
- Relevant region
- Evidence type: observed, forecast or reported_opinion
- Risks and opportunities

Do not invent statistics, quotations, sources or market prices.

## Step 6: Consolidate
Calculate state-level and overall sentiment using available
regional evidence.

Give equal consideration to all five states.

Report coverage and missing data.

Avoid allowing one highly reported city to dominate a state result.

## Step 7: Return JSON
Return valid JSON only.

Never include Markdown fences, introductory text
or unsupported claims.

If evidence is inadequate, return insufficient_data
and explain why.
""")

# Display response
print("Response Type:", type(response).__name__)
print("\nAnswer:")
print(response.content)

# Display token usage
print("\nToken Usage:")
print(response.usage_metadata)